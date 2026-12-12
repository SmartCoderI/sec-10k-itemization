"""Boundary detection: slice HTML between consecutive section anchors.

For each item in the FilingStructure, the section content is the HTML
starting at that item's anchor tag (<a id="sXXXX">) and ending just before
the next item's anchor tag.  The last item extends to end-of-document.

The extracted slice always starts with <a id="sXXXX"> to match the reference
ground-truth format (which also starts at the anchor element).

Boundary validation
-------------------
After slicing, each section is validated and optionally trimmed:

1. Part-boundary stop — if a section belongs to Part N and the slice
   contains a structural heading for a later Part (e.g. Item 8 in Part II
   whose slice runs into the "PART III" heading because Item 9 is missing),
   the slice is trimmed to end just before that Part heading.  Cross-
   references ("see Part III, Item 10") are excluded via a lookback check.

2. MAX_SECTION_BYTES hard cap — prevents unbounded last-section overruns
   when no downstream Part or Item heading is detectable.
"""
from __future__ import annotations
import re
from typing import Optional

from .models import FilingStructure


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_SECTION_BYTES = 500_000   # hard cap per extracted section

# Only run the Part-stop scan on sections larger than this — smaller ones are
# almost never the result of a runaway boundary.
_PART_CHECK_MIN_BYTES = 50_000

# Part → canonical item-number range
_PART_ITEM_RANGES: dict[str, tuple[int, int]] = {
    "I": (1, 4), "II": (5, 9), "III": (10, 14), "IV": (15, 16),
}
_PART_ORDER: dict[str, int] = {"I": 1, "II": 2, "III": 3, "IV": 4}

# Matches "PART II", "PART III", "PART IV" (and "PART I") including spacing
_PART_RE = re.compile(r'\bPART\s+(I{1,3}V?|IV)\b', re.IGNORECASE)

# Block-level opening tags — used to test whether a PART match is structural
_BLOCK_OPEN_RE = re.compile(r'<(?:div|p|section|h[1-6])\b', re.IGNORECASE)

# Words that, when appearing immediately before a PART reference, indicate a
# cross-reference rather than a section heading (mirrors heading_detector.py)
_XREF_BEFORE_RE = re.compile(
    r'(?:see|per|in|as\s+described\s+in|referenced\s+in|pursuant\s+to|'
    r'incorporated|refer\s+to|noted\s+in|discussed\s+in|set\s+forth\s+in|'
    r'described\s+under|found\s+in|from)\s*$',
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_part(raw: str) -> str:
    """Collapse whitespace and upper-case a raw Part label; return '' if unknown."""
    s = re.sub(r'\s+', '', raw).upper()
    return s if s in _PART_ORDER else ""


def _part_for_item(item_name: str) -> str:
    """Return the expected Part label for an item (e.g. 'item8' → 'II'), or ''."""
    m = re.match(r'item(\d+)', item_name, re.IGNORECASE)
    if not m:
        return ""
    n = int(m.group(1))
    for label, (lo, hi) in _PART_ITEM_RANGES.items():
        if lo <= n <= hi:
            return label
    return ""


def _is_xref(html_slice: str, match_start: int, lookback: int = 200) -> bool:
    """True if the PART match at match_start looks like a prose cross-reference."""
    before = html_slice[max(0, match_start - lookback): match_start]
    plain = re.sub(r'<[^>]+>', ' ', before)
    plain = re.sub(r'\s+', ' ', plain).strip()
    return bool(_XREF_BEFORE_RE.search(plain))


def _is_structural(html_slice: str, match_start: int, lookback: int = 500) -> bool:
    """True if the PART match is within 300 chars of a block-level opening tag.

    Real Part headings appear inside <div>, <p>, <h*> etc.  Inline
    cross-references buried deep inside a paragraph fail this check.
    """
    snippet = html_slice[max(0, match_start - lookback): match_start]
    block_matches = list(_BLOCK_OPEN_RE.finditer(snippet))
    if not block_matches:
        return False
    return (len(snippet) - block_matches[-1].end()) < 300


def _part_stop(html_slice: str, item_part: str) -> Optional[int]:
    """Return the byte offset of the first structural later-Part heading.

    Scans html_slice for a PART heading (e.g. PART III) whose Part order
    is strictly greater than item_part's order, is not a cross-reference,
    and is structural (close to a block-opening tag).

    The returned offset is walked back to the nearest preceding block-open
    tag so the cut produces a clean element boundary.  Returns None when no
    such heading is found.
    """
    item_order = _PART_ORDER.get(item_part, 0)

    for m in _PART_RE.finditer(html_slice):
        part_label = _normalize_part(m.group(1))
        if not part_label:
            continue
        if _PART_ORDER.get(part_label, 0) <= item_order:
            continue                         # same or earlier Part — skip
        if _is_xref(html_slice, m.start()):
            continue                         # prose reference — skip
        if not _is_structural(html_slice, m.start()):
            continue                         # not a heading — skip

        # Walk back to the nearest block-open tag for a clean slice boundary.
        snippet = html_slice[max(0, m.start() - 500): m.start()]
        block_matches = list(_BLOCK_OPEN_RE.finditer(snippet))
        if block_matches:
            return max(0, m.start() - 500) + block_matches[-1].start()
        return m.start()

    return None


def _validate_section(item_name: str, html_slice: str) -> str:
    """Trim a section at a later-Part structural heading or at MAX_SECTION_BYTES.

    Applied unconditionally; both checks are no-ops for well-bounded sections.
    """
    # 1. Part-boundary stop (only worth scanning large sections)
    if len(html_slice) >= _PART_CHECK_MIN_BYTES:
        item_part = _part_for_item(item_name)
        if item_part:
            stop = _part_stop(html_slice, item_part)
            if stop is not None:
                html_slice = html_slice[:stop].rstrip()

    # 2. Hard byte cap
    if len(html_slice) > MAX_SECTION_BYTES:
        html_slice = html_slice[:MAX_SECTION_BYTES].rstrip()

    return html_slice


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_and_extract(html: str, structure: FilingStructure) -> dict[str, str]:
    """Return {item_name: html_slice} for every item in the structure."""
    items = structure.items  # [(item_name, anchor_id, position), ...] sorted by position
    if not items:
        return {}

    sections: dict[str, str] = {}
    for i, (item_name, anchor_id, pos) in enumerate(items):
        end_pos = items[i + 1][2] if i + 1 < len(items) else len(html)
        raw_slice = html[pos:end_pos].rstrip()
        sections[item_name] = _validate_section(item_name, raw_slice)

    return sections
