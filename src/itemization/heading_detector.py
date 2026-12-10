"""Heading-text section detector for non-Workiva-anchor filings.

For filings that do not use Workiva s+32hex anchors, this module finds
10-K section boundaries by scanning for explicit "Item N." heading text
in the HTML.

Heading patterns
----------------
  "Item 1."           "ITEM 1."           "Item 1A."
  "Item 1A ."         "ITEM 9B."          "Item 15."
  "Item 1 Business"   "Item 7A. Quantitative..."

Disambiguation
--------------
Headings are distinguished from cross-references using three signals:
  1. Font/style context: headings are usually inside bold/prominent spans.
  2. Structural position: headings appear at the start of a <div>, not
     embedded in a sentence.
  3. Preceding whitespace: headings are preceded by block-level tags.

For V2 we use a simple conservative approach:
  - Reject matches preceded by "see", "as described in", "per", "in",
    "referenced in", "pursuant to", "incorporated" (cross-reference markers).
  - Require the match to be within the first 200 chars of a text block
    (not buried deep in a paragraph).
"""
from __future__ import annotations
import re
from typing import Optional

from .models import Candidate
from .candidate_scorer import _parse_item_number
from .normalizer import to_plain_text


# Matches "Item 1.", "ITEM 1A.", "Item 9B." etc. including HTML entity spaces
_HEADING_RE = re.compile(
    r'(?:<[^>]+>)*'                       # optional preceding tags
    r'(?:item|ITEM)\s*'
    r'(?:&#160;|&nbsp;|\xa0|\s)*'          # non-breaking spaces
    r'(\d{1,2})'                           # item number
    r'\s*([ABCabc]?)'                      # optional letter
    r'(?:&#160;|&nbsp;|\xa0|\s|\.)*',     # trailing separators
    re.IGNORECASE,
)

# Cross-reference markers that precede in-text item references
_XREF_RE = re.compile(
    r'(?:see|per|in|as described in|referenced in|pursuant to|'
    r'incorporated|refer to|noted in|discussed in|set forth in|'
    r'described under|found in)\s+$',
    re.IGNORECASE,
)

# Block-level tags that indicate a new structural element
_BLOCK_TAG_RE = re.compile(r'</?(div|p|section|article|h[1-6])\b', re.IGNORECASE)

# Minimum document offset to start looking (skip cover page / TOC area)
MIN_OFFSET = 20_000

# Max chars to look back before a heading match to check for cross-ref markers
XREF_LOOKBACK = 150


def _is_cross_reference(html: str, match_start: int) -> bool:
    """Return True if the Item N match looks like a cross-reference."""
    before = html[max(0, match_start - XREF_LOOKBACK): match_start]
    # Strip tags to get preceding plain text
    plain_before = re.sub(r'<[^>]+>', ' ', before)
    plain_before = re.sub(r'\s+', ' ', plain_before).strip()
    return bool(_XREF_RE.search(plain_before))


def _preceding_block_distance(html: str, match_start: int) -> int:
    """Return chars since last block-level tag before match_start."""
    snippet = html[max(0, match_start - 2000): match_start]
    matches = list(_BLOCK_TAG_RE.finditer(snippet))
    if not matches:
        return 2000
    return len(snippet) - matches[-1].end()


def find_heading_candidates(html: str) -> list[Candidate]:
    """Return Candidate list from heading-text detection (no anchors needed)."""
    candidates: list[Candidate] = []
    seen_items: set[str] = set()

    for m in _HEADING_RE.finditer(html[MIN_OFFSET:]):
        abs_pos = m.start() + MIN_OFFSET

        # Build plain-text window for context
        plain_window = to_plain_text(html[abs_pos: abs_pos + 400])

        # Try to extract item name from the matched text
        item_name = _parse_item_number(plain_window)
        if not item_name:
            continue

        # Skip cross-references
        if _is_cross_reference(html, abs_pos):
            continue

        # Skip if heading is buried far from a block tag (likely inline)
        if _preceding_block_distance(html, abs_pos) > 500:
            continue

        # Prefer first occurrence of each item (section heading, not footer)
        if item_name in seen_items:
            continue
        seen_items.add(item_name)

        # Walk backward to the nearest opening block tag for a cleaner start
        boundary = _find_block_start(html, abs_pos)

        candidates.append(Candidate(
            anchor_id=f"heading_{item_name}",   # synthetic ID
            position=boundary,
            item_name=item_name,
            score=0.85,
            toc_label=None,
            section_text=plain_window,
            source="heading_text",
        ))

    return candidates


def _find_block_start(html: str, pos: int, lookback: int = 500) -> int:
    """Walk back up to lookback chars to find the opening <div or <p tag."""
    snippet = html[max(0, pos - lookback): pos]
    # Find last opening block tag
    m = None
    for cand in _BLOCK_TAG_RE.finditer(snippet):
        if not cand.group().startswith('</'):
            m = cand
    if m:
        return max(0, pos - lookback) + m.start()
    return pos
