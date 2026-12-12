"""V3 extractor: V2 + three targeted LLM passes.

Design
------
1. Run V2 deterministic pipeline (anchor or heading detection).
2. Preliminary reconstruct_dag to assess structure quality.
3. Three independent LLM passes (each degrades gracefully if LLM unavailable):

   Pass 2 — Disambiguation
     Trigger : required items where top-2 candidates are within AMBIGUITY_MARGIN
     Action  : boost selected candidate score to LLM_SCORE, penalise others
               below MIN_SCORE so DAG ignores them

   Pass 1 — Classification
     Trigger : required items missing OR in structure with score < LOW_CONF_THRESHOLD
     For s32  : send ambiguous anchor headings to classify_headings()
     For non-s32: send plain text + target items to locate_items()
     Action  : inject LLM-assigned Candidates (score LLM_SCORE)

   If any pass produced changes, re-run reconstruct_dag.

4. detect_and_extract to get section HTML slices.

   Pass 3 — Boundary recovery
     Trigger : extracted section > LARGE_SECTION_BYTES
     Action  : split section into numbered text blocks, ask find_block_boundary(),
               trim HTML slice at the returned byte offset

5. Return ExtractionResult.

The LLM never generates filing content — it only returns labels and anchor IDs.
The backend always extracts text from the original HTML.
"""
from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import yaml

from .edgar_parser import extract_10k
from .candidate_generator import generate_candidates
from .heading_detector import find_heading_candidates
from .dag_reconstructor import reconstruct_dag, MIN_SCORE
from .boundary_detector import detect_and_extract
from .normalizer import to_plain_text
from .models import Candidate, ExtractionResult, ITEM_NAMES, _REQUIRED_ITEMS_SET
from .v2_extractor import (
    _has_workiva_anchors,
    _build_part_zones,
    _apply_part_boost,
    _expand_combined_candidates,
    build_toc_map_extended,
    V2CandidateScorer,
)
from .llm_client import (
    classify_headings,
    disambiguate_candidates as _llm_disambiguate,
    find_block_boundary as _llm_find_boundary,
    locate_items,
)

_DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "configs" / "canonical_items.yaml"
_DEFAULT_V3_CONFIG = Path(__file__).parent.parent.parent / "configs" / "v3.yaml"

_REQUIRED_ITEMS = _REQUIRED_ITEMS_SET

# Thresholds
LOW_CONF_THRESHOLD  = 0.65   # required items below this score trigger classification
AMBIGUITY_MARGIN    = 0.15   # top-2 within this margin triggers disambiguation
LARGE_SECTION_BYTES = 200_000  # sections above this trigger boundary recovery
LLM_SCORE           = 0.80   # score assigned to LLM-sourced candidates
LLM_SECTION_CHARS   = 5_000  # chars of plain text sent for non-s32 locate pass
MIN_CONTENT_OFFSET  = 20_000  # don't search for item starts before this byte
_MAX_BOUNDARY_BLOCKS = 20    # blocks sent to find_block_boundary


def _load_v3_config(path: Optional[Path]) -> dict:
    cfg_path = path or _DEFAULT_V3_CONFIG
    try:
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Quality assessment helpers
# ---------------------------------------------------------------------------

def _missing_required(structure) -> set[str]:
    resolved = {name for name, _, _ in structure.items}
    return _REQUIRED_ITEMS - resolved


def _low_confidence_items(candidates: list[Candidate], structure) -> set[str]:
    """Required items in structure whose best candidate score < LOW_CONF_THRESHOLD."""
    best: dict[str, float] = {}
    for c in candidates:
        if c.item_name:
            best[c.item_name] = max(best.get(c.item_name, 0.0), c.score)
    resolved = {name for name, _, _ in structure.items}
    return {
        item for item in _REQUIRED_ITEMS
        if item in resolved and best.get(item, 0.0) < LOW_CONF_THRESHOLD
    }


def _ambiguous_groups(candidates: list[Candidate]) -> list[dict]:
    """Return disambiguation groups for required items where top-2 scores are close."""
    by_item: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if c.item_name in _REQUIRED_ITEMS and c.score >= MIN_SCORE:
            by_item[c.item_name].append(c)

    groups = []
    for item_name, cands in by_item.items():
        sorted_cands = sorted(cands, key=lambda c: c.score, reverse=True)
        if len(sorted_cands) < 2:
            continue
        if sorted_cands[0].score - sorted_cands[1].score <= AMBIGUITY_MARGIN:
            groups.append({
                "item_name": item_name,
                "candidates": [
                    {
                        "id": c.anchor_id,
                        "heading_text": (c.toc_label or c.section_text or "")[:200],
                        "score": round(c.score, 3),
                    }
                    for c in sorted_cands[:5]
                ],
            })
    return groups


# ---------------------------------------------------------------------------
# LLM result application helpers
# ---------------------------------------------------------------------------

def _apply_llm_classifications(
    candidates: list[Candidate],
    classifications: dict[str, str],
) -> list[Candidate]:
    """Return a new list with LLM-assigned items injected as high-confidence Candidates."""
    llm_candidates: list[Candidate] = []
    anchor_map = {c.anchor_id: c for c in candidates}

    for anchor_id, item_name in classifications.items():
        if item_name == "null" or not item_name:
            continue
        if item_name not in ITEM_NAMES:
            continue
        base = anchor_map.get(anchor_id)
        if base is None:
            continue
        if base.item_name and base.score >= LLM_SCORE:
            continue   # already high-confidence — don't override
        llm_candidates.append(Candidate(
            anchor_id=anchor_id,
            position=base.position,
            item_name=item_name,
            score=LLM_SCORE,
            toc_label=base.toc_label,
            section_text=base.section_text,
            source="llm_classify",
        ))

    return candidates + llm_candidates


def _apply_disambiguations(
    candidates: list[Candidate],
    selections: dict[str, str],
) -> None:
    """In-place: boost selected candidate score, penalise competitors below MIN_SCORE."""
    for c in candidates:
        if not c.item_name or c.item_name not in selections:
            continue
        if c.anchor_id == selections[c.item_name]:
            c.score = max(c.score, LLM_SCORE)
        else:
            c.score = MIN_SCORE - 0.01   # DAG _build_nodes will drop it


# ---------------------------------------------------------------------------
# V2 candidate pipeline (re-exposed so V3 can intercept mid-flow)
# ---------------------------------------------------------------------------

def _run_v2_candidates(html: str, cfg: str) -> list[Candidate]:
    """Run the V2 scoring pipeline and return candidates (before reconstruct)."""
    if _has_workiva_anchors(html):
        candidates = generate_candidates(html)
        toc_all = build_toc_map_extended(html)
        for c in candidates:
            if c.toc_label is None and c.anchor_id in toc_all:
                c.toc_label = toc_all[c.anchor_id]

        scorer = V2CandidateScorer(cfg)
        scored = scorer.score_all(candidates)
        scored = _expand_combined_candidates(scored)
        zones = _build_part_zones(html)
        scored = _apply_part_boost(scored, zones)
    else:
        scored = find_heading_candidates(html)

    return scored


# ---------------------------------------------------------------------------
# Helpers for locate_items (non-s32 filings)
# ---------------------------------------------------------------------------

def _find_in_html(html: str, text: str, min_offset: int = MIN_CONTENT_OFFSET) -> Optional[int]:
    """Find start position of `text` in html after min_offset (case-insensitive)."""
    needle = text.strip()
    if not needle:
        return None
    idx = html.lower().find(needle.lower(), min_offset)
    if idx >= 0:
        return idx
    collapsed = re.sub(r'\s+', ' ', needle).strip()
    for m in re.finditer(re.escape(collapsed), html, re.IGNORECASE):
        if m.start() >= min_offset:
            return m.start()
    return None


def _build_llm_text_candidates(html: str, llm_items: list[dict]) -> list[Candidate]:
    """Convert locate_items results into Candidates with real HTML positions."""
    candidates: list[Candidate] = []
    seen_items: set[str] = set()

    for entry in llm_items:
        item_name = entry.get("item_name")
        start_text = entry.get("start_text", "")
        if not item_name or item_name in seen_items:
            continue

        pos = _find_in_html(html, start_text)
        if pos is None:
            continue

        seen_items.add(item_name)
        candidates.append(Candidate(
            anchor_id=f"llm_{item_name}",
            position=pos,
            item_name=item_name,
            score=LLM_SCORE,
            toc_label=None,
            section_text=start_text,
            source="llm_find",
        ))

    return candidates


# ---------------------------------------------------------------------------
# Pass 1 — Classification
# ---------------------------------------------------------------------------

def _pass_classify(
    html: str,
    candidates: list[Candidate],
    is_s32: bool,
    target_items: set[str],
) -> tuple[list[Candidate], int, list[str]]:
    """Inject LLM candidates for missing or low-confidence required items.

    Returns (updated_candidates, calls_made, warning_strings).
    """
    warn: list[str] = []

    if is_s32:
        # Send ambiguous / unassigned anchor headings to the classifier
        to_classify = [c for c in candidates if not c.item_name or c.score < LLM_SCORE]
        entries = [
            {"id": c.anchor_id, "heading_text": (c.toc_label or c.section_text or "")[:300]}
            for c in to_classify[:10]
        ]
        if not entries:
            return candidates, 0, warn
        try:
            classifications = classify_headings(entries)
            candidates = _apply_llm_classifications(candidates, classifications)
            return candidates, 1, warn
        except Exception:  # noqa: BLE001
            warn.append("llm_classify_failed")
            return candidates, 0, warn

    else:
        # Non-s32: locate target items in plain text
        target_list = sorted(target_items)
        plain = to_plain_text(html[MIN_CONTENT_OFFSET:MIN_CONTENT_OFFSET + 80_000])
        try:
            llm_items = locate_items(plain, target_items=target_list, max_chars=LLM_SECTION_CHARS)
            llm_cands = _build_llm_text_candidates(html, llm_items)
            return candidates + llm_cands, 1, warn
        except Exception:  # noqa: BLE001
            warn.append("llm_locate_failed")
            return candidates, 0, warn


# ---------------------------------------------------------------------------
# Pass 2 — Disambiguation
# ---------------------------------------------------------------------------

def _pass_disambiguate(
    candidates: list[Candidate],
) -> tuple[int, list[str]]:
    """Boost the LLM-selected candidate for each ambiguous item, penalise others.

    Modifies candidates in-place. Returns (calls_made, warning_strings).
    """
    warn: list[str] = []
    groups = _ambiguous_groups(candidates)
    if not groups:
        return 0, warn
    try:
        selections = _llm_disambiguate(groups)
        if selections:
            _apply_disambiguations(candidates, selections)
            return 1, warn
        return 0, warn
    except Exception:  # noqa: BLE001
        warn.append("llm_disambiguate_failed")
        return 0, warn


# ---------------------------------------------------------------------------
# Pass 3 — Boundary recovery
# ---------------------------------------------------------------------------

def _extract_html_blocks(html_slice: str, num_blocks: int = _MAX_BOUNDARY_BLOCKS) -> list[dict]:
    """Split html_slice into equally-spaced blocks with byte offsets and text summaries."""
    if not html_slice:
        return []
    block_size = max(len(html_slice) // num_blocks, 1)
    blocks: list[dict] = []
    for i in range(num_blocks):
        start = i * block_size
        if start >= len(html_slice):
            break
        end = min(start + block_size, len(html_slice))
        plain = to_plain_text(html_slice[start:end])[:200].strip()
        blocks.append({"id": i + 1, "byte_offset": start, "text": plain})
    return blocks


def _trim_at_block(html_slice: str, blocks: list[dict], boundary_id: int) -> str:
    """Trim html_slice at the byte offset of the boundary block."""
    target = next((b for b in blocks if b["id"] == boundary_id), None)
    if target is None:
        return html_slice
    offset = target["byte_offset"]
    if offset < 10_000:   # ignore implausibly early boundaries
        return html_slice
    return html_slice[:offset].rstrip()


def _pass_boundary(
    sections: dict[str, str],
) -> tuple[dict[str, str], int, list[str]]:
    """Trim overrun sections identified by LLM boundary detection.

    Returns (updated_sections, calls_made, warning_strings).
    """
    large = {k: v for k, v in sections.items() if len(v) > LARGE_SECTION_BYTES}
    if not large:
        return sections, 0, []

    new_sections = dict(sections)
    calls = 0
    warn: list[str] = []

    for item_name, html_slice in large.items():
        try:
            blocks = _extract_html_blocks(html_slice)
            llm_blocks = [{"id": b["id"], "text": b["text"]} for b in blocks]
            boundary_id = _llm_find_boundary(item_name, llm_blocks)
            if boundary_id is not None:
                trimmed = _trim_at_block(html_slice, blocks, boundary_id)
                if len(trimmed) < len(html_slice):
                    new_sections[item_name] = trimmed
                    calls += 1
        except Exception:  # noqa: BLE001
            warn.append(f"llm_boundary_failed_{item_name}")

    return new_sections, calls, warn


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_filing_v3(
    path: Path,
    config_path: Optional[Path] = None,
    v3_config_path: Optional[Path] = None,
) -> Optional[ExtractionResult]:
    """V3 extraction: V2 pipeline + three targeted LLM passes."""
    cfg = str(config_path or _DEFAULT_CONFIG)
    v3_cfg = _load_v3_config(v3_config_path)
    llm_enabled = bool((v3_cfg.get("llm") or {}).get("enabled", True))

    result = extract_10k(path)
    if result is None:
        return None
    accession, html = result

    warnings: list[str] = []
    llm_calls = 0

    # --- Step 1: V2 candidates ---
    is_s32 = _has_workiva_anchors(html)
    candidates = _run_v2_candidates(html, cfg)

    if not is_s32 and not candidates:
        warnings.append("no_workiva_anchors_using_heading_detector")
        warnings.append("no_headings_found")

    # --- Step 2: Preliminary reconstruction ---
    structure = reconstruct_dag(accession, candidates)
    if not structure.items:
        warnings.append("no_items_resolved")

    # --- Step 3: LLM passes ---
    if llm_enabled:
        any_pass = False

        # Pass 2 — Disambiguation (run on preliminary candidates before adding new ones)
        dis_calls, dis_warn = _pass_disambiguate(candidates)
        llm_calls += dis_calls
        warnings.extend(dis_warn)
        any_pass = any_pass or bool(dis_calls)

        # Pass 1 — Classification for missing / low-confidence items
        missing = _missing_required(structure)
        low_conf = _low_confidence_items(candidates, structure)
        if missing or low_conf:
            candidates, cls_calls, cls_warn = _pass_classify(
                html, candidates, is_s32, missing | low_conf
            )
            llm_calls += cls_calls
            warnings.extend(cls_warn)
            any_pass = any_pass or bool(cls_calls)

        # Re-reconstruct if anything changed
        if any_pass:
            structure = reconstruct_dag(accession, candidates)
            if not structure.items:
                warnings.append("no_items_resolved_after_llm")

    # --- Step 4: Boundary detection ---
    sections = detect_and_extract(html, structure)

    # --- Step 5: Pass 3 — Boundary recovery for large sections ---
    if llm_enabled:
        sections, bnd_calls, bnd_warn = _pass_boundary(sections)
        llm_calls += bnd_calls
        warnings.extend(bnd_warn)

    if llm_calls:
        warnings.append(f"llm_calls={llm_calls}")

    return ExtractionResult(
        accession=accession,
        sections=sections,
        structure=structure,
        warnings=warnings,
    )
