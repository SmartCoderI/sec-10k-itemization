"""V2 extractor: algorithm-improved extraction.

Enhancements over V1
--------------------
1. Fuzzy TOC label matching (rapidfuzz WRatio) — catches non-standard labels
   that V1's exact keyword table misses.
2. Heading-text detection fallback — for filings that do not use Workiva
   s+32hex anchors, scans for explicit "Item N." text in the HTML and uses
   those positions as section boundaries.
3. Combined-item splitting — detects "Items 7 and 7A" TOC labels and assigns
   both item names to the same anchor.
4. Part-context scoring boost — anchors inside a known PART zone get a small
   score boost when their item assignment is consistent with that part.
5. TOC scan extension — searches further into the document for secondary TOC
   tables that V1's 350KB window misses.

Format detection
----------------
  - If Workiva s+32hex anchors present → use V1 anchor pipeline + V2 fuzzy pass.
  - Otherwise                           → use V2 heading-text detector.
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Optional

from .edgar_parser import extract_10k
from .candidate_generator import generate_candidates, build_toc_map, SECTION_TEXT_WINDOW
from .candidate_scorer import CandidateScorer, _parse_item_number
from .fuzzy_matcher import FuzzyMatcher
from .heading_detector import find_heading_candidates
from .dag_reconstructor import reconstruct_dag
from .boundary_detector import detect_and_extract
from .models import Candidate, ExtractionResult, FilingStructure

_WORKIVA_ANCHOR = re.compile(r'<a\s[^>]*\bid="s[0-9A-Fa-f]{32}"', re.IGNORECASE)

# How far into the document to scan for a secondary TOC (V2 extends V1's 350KB)
TOC_SCAN_BYTES_V2 = 600_000

# PART markers — used for context scoring
_PART_RE = re.compile(
    r'\bPART\s+(I{1,3}V?|IV)\b',
    re.IGNORECASE,
)
PART_ITEM_RANGES: dict[str, tuple[int, int]] = {
    "I": (1, 4), "II": (5, 9), "III": (10, 14), "IV": (15, 16),
}

# Combined-item TOC label: "Items 7 and 7A", "Items 10, 11, 12, 13, 14"
_COMBINED_RE = re.compile(
    r'\bitems?\s+((?:\d+[abc]?(?:\s*,\s*|\s+and\s+)){1,}(?:\d+[abc]?))\b',
    re.IGNORECASE,
)

_DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "configs" / "canonical_items.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_workiva_anchors(html: str) -> bool:
    return bool(_WORKIVA_ANCHOR.search(html))


def _build_part_zones(html: str) -> list[tuple[str, int]]:
    """Return [(part_label, char_position), ...] for PART markers in the HTML."""
    zones = []
    for m in _PART_RE.finditer(html):
        part_label = re.sub(r'\s+', '', m.group(1)).upper()
        # Normalize "IIII" → "IV" etc.
        if part_label not in ("I", "II", "III", "IV"):
            continue
        zones.append((part_label, m.start()))
    return zones


def _part_for_position(pos: int, zones: list[tuple[str, int]]) -> Optional[str]:
    """Return which PART the given position falls in, or None."""
    current = None
    for label, z_pos in zones:
        if z_pos <= pos:
            current = label
        else:
            break
    return current


def _item_num(item_name: str) -> Optional[int]:
    m = re.match(r'item(\d+)', item_name)
    return int(m.group(1)) if m else None


def _apply_part_boost(
    candidates: list[Candidate],
    zones: list[tuple[str, int]],
    boost: float = 0.05,
) -> list[Candidate]:
    """Add a small score boost when item assignment is consistent with its PART zone."""
    for c in candidates:
        if not c.item_name or c.score <= 0:
            continue
        part = _part_for_position(c.position, zones)
        if not part:
            continue
        lo, hi = PART_ITEM_RANGES.get(part, (0, 0))
        num = _item_num(c.item_name)
        if num and lo <= num <= hi:
            c.score = min(1.0, c.score + boost)
    return candidates


def _split_combined_label(label: str) -> list[str]:
    """Extract individual item names from a combined TOC label like 'Items 7 and 7A'.

    Returns a list of canonical item names (may be empty if not a combined label).
    """
    m = _COMBINED_RE.search(label)
    if not m:
        return []
    # Parse the matched item list
    raw = m.group(1)
    tokens = re.split(r'[\s,]+(?:and\s+)?', raw)
    items = []
    for tok in tokens:
        tok = tok.strip().lower().rstrip(',')
        if not tok:
            continue
        # Build item name: "7a" → "item7a", "10" → "item10"
        item = _parse_item_number("item " + tok)
        if item:
            items.append(item)
    return items


def _expand_combined_candidates(
    candidates: list[Candidate],
) -> list[Candidate]:
    """For combined items, duplicate the candidate with each item name."""
    expanded: list[Candidate] = []
    for c in candidates:
        if c.toc_label:
            extras = _split_combined_label(c.toc_label)
            if len(extras) >= 2:
                for i, item_name in enumerate(extras):
                    dup = Candidate(
                        anchor_id=c.anchor_id,
                        position=c.position,
                        item_name=item_name,
                        score=c.score - i * 0.02,  # tiny decay for secondary items
                        toc_label=c.toc_label,
                        section_text=c.section_text,
                        source="combined_item",
                    )
                    expanded.append(dup)
                continue
        expanded.append(c)
    return expanded


# ---------------------------------------------------------------------------
# V2 enhanced scorer
# ---------------------------------------------------------------------------

class V2CandidateScorer(CandidateScorer):
    """V1 scorer + fuzzy TOC/section-text matching as a fallback pass."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        self._fuzzy = FuzzyMatcher(config_path)

    def score(self, candidate: Candidate) -> Candidate:
        # Run V1 passes first
        c = super().score(candidate)

        # If V1 is confident enough, done
        if c.item_name and c.score >= 0.70:
            return c

        # V2 pass A: fuzzy match on TOC label
        if c.toc_label:
            result = self._fuzzy.match_toc_label(c.toc_label)
            if result:
                new_item, new_score = result
                if new_score > (c.score or 0.0):
                    c.item_name = new_item
                    c.score = new_score
                    c.source = "fuzzy_toc"
                    if c.score >= 0.70:
                        return c

        # V2 pass B: fuzzy match on section text
        if c.section_text:
            result = self._fuzzy.match_section_text(c.section_text)
            if result:
                new_item, new_score = result
                if new_score > (c.score or 0.0):
                    c.item_name = new_item
                    c.score = new_score
                    c.source = "fuzzy_section"

        return c


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_filing_v2(
    path: Path,
    config_path: Optional[Path] = None,
) -> Optional[ExtractionResult]:
    """V2 extraction: format-aware, fuzzy-matched, combined-item-aware."""
    cfg = str(config_path or _DEFAULT_CONFIG)

    result = extract_10k(path)
    if result is None:
        return None
    accession, html = result

    warnings: list[str] = []

    if _has_workiva_anchors(html):
        # --- Workiva s32 path: V1 pipeline + V2 enhancements ---
        candidates = generate_candidates(html)

        # Expand TOC map using extended scan window
        toc_extended = build_toc_map(html)   # already uses 350KB; re-call with extended snippet
        # Patch any candidate whose anchor is in the extended map but not the original
        toc_all = build_toc_map_extended(html)
        for c in candidates:
            if c.toc_label is None and c.anchor_id in toc_all:
                c.toc_label = toc_all[c.anchor_id]

        scorer = V2CandidateScorer(cfg)
        scored = scorer.score_all(candidates)

        # Combined-item expansion
        scored = _expand_combined_candidates(scored)

        # Part-context boost
        zones = _build_part_zones(html)
        scored = _apply_part_boost(scored, zones)

    else:
        # --- Heading-text fallback path ---
        warnings.append("no_workiva_anchors_using_heading_detector")
        scored = find_heading_candidates(html)
        if not scored:
            warnings.append("no_headings_found")

    structure = reconstruct_dag(accession, scored)
    if not structure.items:
        warnings.append("no_items_resolved")

    sections = detect_and_extract(html, structure)

    return ExtractionResult(
        accession=accession,
        sections=sections,
        structure=structure,
        warnings=warnings,
    )


def build_toc_map_extended(html: str) -> dict[str, str]:
    """Like build_toc_map but scans up to 600KB instead of 350KB."""
    from bs4 import BeautifulSoup
    import warnings as _warnings
    try:
        from bs4 import XMLParsedAsHTMLWarning
        _warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    except ImportError:
        pass

    _ANCHOR_HREF_VALUE = re.compile(r'^#s[0-9A-Fa-f]{32}$', re.IGNORECASE)
    snippet = html[:TOC_SCAN_BYTES_V2]
    toc_map: dict[str, str] = {}
    try:
        soup = BeautifulSoup(snippet, "lxml")
    except Exception:
        return toc_map

    for a_tag in soup.find_all("a", href=_ANCHOR_HREF_VALUE):
        href = a_tag.get("href", "")
        m = re.match(r"#(s[0-9A-Fa-f]{32})$", href, re.IGNORECASE)
        if not m:
            continue
        anchor_id = m.group(1)
        tr = a_tag.find_parent("tr")
        if tr:
            label_parts = []
            for cell in tr.find_all(["td", "th"]):
                if not cell.find("a", href=True):
                    t = cell.get_text(" ", strip=True)
                    if t:
                        label_parts.append(t)
            if label_parts:
                label = re.sub(r'[\xa0​]+', ' ', " ".join(label_parts))
                label = re.sub(r'\s+', ' ', label).strip()
                if label:
                    toc_map[anchor_id] = label
    return toc_map
