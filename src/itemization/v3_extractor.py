"""V3 extractor: V2 + minimal LLM fallback.

Design
------
1. Run V2 deterministic pipeline (anchor or heading detection).
2. Evaluate result quality: count missing required items.
3. If quality is insufficient (>= UNRESOLVED_THRESHOLD missing required items,
   OR no headings were found, OR no items resolved at all):
   - s32-anchor filings: collect unresolved/ambiguous candidates, ask LLM to
     classify them by anchor_id → item_name.
   - Non-s32 filings with no headings: extract plain text from document body,
     ask LLM to find section starts by text snippet, then locate those snippets
     in the original HTML to get positions.
4. Inject LLM-assigned Candidates (score 0.80) and re-run reconstruct +
   boundary_detector.
5. If LLM is unavailable or fails, return V2 result unchanged (graceful degradation).

LLM calls are charged per filing; this module minimises token usage by sending
only TOC labels + 300-char section-text snippets, never raw HTML.
"""
from __future__ import annotations
import re
import yaml
from pathlib import Path
from typing import Optional

from .edgar_parser import extract_10k
from .candidate_generator import generate_candidates
from .candidate_scorer import CandidateScorer
from .fuzzy_matcher import FuzzyMatcher
from .heading_detector import find_heading_candidates
from .structure_reconstructor import reconstruct
from .boundary_detector import detect_and_extract
from .normalizer import to_plain_text
from .models import Candidate, ExtractionResult, ITEM_NAMES
from .v2_extractor import (
    _has_workiva_anchors,
    _build_part_zones,
    _apply_part_boost,
    _expand_combined_candidates,
    build_toc_map_extended,
    V2CandidateScorer,
)
from .llm_client import classify_candidates, find_items_in_text

_DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "configs" / "canonical_items.yaml"
_DEFAULT_V3_CONFIG = Path(__file__).parent.parent.parent / "configs" / "v3.yaml"

# Items that every 10-K is expected to contain; absence triggers LLM.
_REQUIRED_ITEMS = frozenset([
    "item1", "item1a", "item2", "item3", "item4",
    "item5", "item7", "item8",
    "item9", "item9a", "item9b",
    "item10", "item11", "item12", "item13", "item14",
    "item15", "signatures",
])

# Default trigger thresholds (overridden by v3.yaml)
UNRESOLVED_THRESHOLD = 2    # >= N missing required items → LLM
SCORE_MARGIN = 0.15         # top-2 candidates within this margin → ambiguous
LLM_SCORE = 0.80            # score assigned to LLM-sourced candidates
LLM_SECTION_CHARS = 5_000   # chars of plain text to send for no-heading filings
MIN_CONTENT_OFFSET = 20_000 # don't search for item starts before this byte


def _load_v3_config(path: Optional[Path]) -> dict:
    cfg_path = path or _DEFAULT_V3_CONFIG
    try:
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _missing_required(structure) -> set[str]:
    resolved = {name for name, _, _ in structure.items}
    return _REQUIRED_ITEMS - resolved


def _needs_llm(result: ExtractionResult, threshold: int) -> bool:
    if "no_items_resolved" in result.warnings:
        return True
    if "no_headings_found" in result.warnings:
        return True
    return len(_missing_required(result.structure)) >= threshold


def _ambiguous_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Return candidates with no item assignment or score below LLM_SCORE."""
    return [c for c in candidates if not c.item_name or c.score < LLM_SCORE]


def _build_candidate_entries(candidates: list[Candidate], max_entries: int = 10) -> list[dict]:
    """Format candidates for the LLM classify prompt."""
    entries = []
    for c in candidates[:max_entries]:
        entries.append({
            "id": c.anchor_id,
            "toc_label": c.toc_label or "",
            "section_text": (c.section_text or "")[:300],
        })
    return entries


def _apply_llm_classifications(
    candidates: list[Candidate],
    classifications: dict[str, str],
) -> list[Candidate]:
    """Return a new list with LLM-assigned items injected as new high-confidence Candidates."""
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
        # Only inject if LLM score beats existing assignment
        if base.item_name and base.score >= LLM_SCORE:
            continue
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


def _find_in_html(html: str, text: str, min_offset: int = MIN_CONTENT_OFFSET) -> Optional[int]:
    """Find the start position of `text` in html after min_offset (case-insensitive).

    Tries exact match first, then collapsed-whitespace match.
    """
    needle = text.strip()
    if not needle:
        return None
    idx = html.lower().find(needle.lower(), min_offset)
    if idx >= 0:
        return idx
    # Try matching with collapsed whitespace
    collapsed = re.sub(r'\s+', ' ', needle).strip()
    for m in re.finditer(re.escape(collapsed), html, re.IGNORECASE):
        if m.start() >= min_offset:
            return m.start()
    return None


def _build_llm_text_candidates(
    html: str,
    llm_items: list[dict],
) -> list[Candidate]:
    """Convert LLM find_items_in_text results into Candidates with real positions."""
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
# Public API
# ---------------------------------------------------------------------------

def extract_filing_v3(
    path: Path,
    config_path: Optional[Path] = None,
    v3_config_path: Optional[Path] = None,
) -> Optional[ExtractionResult]:
    """V3 extraction: V2 pipeline + LLM fallback for unresolved items."""
    cfg = str(config_path or _DEFAULT_CONFIG)
    v3_cfg = _load_v3_config(v3_config_path)
    threshold = int(
        (v3_cfg.get("llm") or {}).get("unresolved_item_count", UNRESOLVED_THRESHOLD)
    )
    llm_enabled = bool(
        (v3_cfg.get("llm") or {}).get("enabled", True)
    )

    result = extract_10k(path)
    if result is None:
        return None
    accession, html = result

    warnings: list[str] = []
    llm_calls = 0

    # --- Step 1: run V2 candidate pipeline ---
    is_s32 = _has_workiva_anchors(html)
    candidates = _run_v2_candidates(html, cfg)

    if not is_s32 and not candidates:
        warnings.append("no_workiva_anchors_using_heading_detector")
        warnings.append("no_headings_found")

    # --- Step 2: reconstruct to assess quality ---
    structure = reconstruct(accession, candidates)
    if not structure.items:
        warnings.append("no_items_resolved")

    missing = _missing_required(structure)
    trigger = llm_enabled and _needs_llm(
        ExtractionResult(accession, {}, structure, warnings), threshold
    )

    # --- Step 3: LLM pass if needed ---
    if trigger:
        if is_s32:
            # Classify ambiguous/unassigned anchor candidates
            ambiguous = _ambiguous_candidates(candidates)
            if ambiguous:
                entries = _build_candidate_entries(ambiguous)
                try:
                    classifications = classify_candidates(entries)
                    llm_calls += 1
                    candidates = _apply_llm_classifications(candidates, classifications)
                except Exception:  # noqa: BLE001
                    warnings.append("llm_classify_failed")

        else:
            # For non-s32 / no-heading: send plain text to LLM
            plain = to_plain_text(html[MIN_CONTENT_OFFSET:MIN_CONTENT_OFFSET + 80_000])
            try:
                llm_items = find_items_in_text(plain, max_chars=LLM_SECTION_CHARS)
                llm_calls += 1
                llm_candidates = _build_llm_text_candidates(html, llm_items)
                candidates = candidates + llm_candidates
            except Exception:  # noqa: BLE001
                warnings.append("llm_find_failed")

        # Re-run reconstruct with augmented candidates
        structure = reconstruct(accession, candidates)
        if not structure.items:
            warnings.append("no_items_resolved_after_llm")

    if llm_calls:
        warnings.append(f"llm_calls={llm_calls}")

    sections = detect_and_extract(html, structure)

    return ExtractionResult(
        accession=accession,
        sections=sections,
        structure=structure,
        warnings=warnings,
    )
