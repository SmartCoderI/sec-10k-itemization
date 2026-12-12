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
Headings are distinguished from cross-references and TOC entries using:
  1. Cross-reference markers: reject if preceded by "see", "per", etc.
  2. Structural position: reject if buried far from a block-level tag.
  3. Best-candidate selection: for each item, among all occurrences that pass
     filters 1-2, prefer the one with the most plain-text content in the next
     CONTENT_SCORE_WINDOW HTML chars. TOC rows have almost no content after
     them (just more TOC entries), while real section headings are followed by
     paragraphs of text.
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

# Window of HTML chars used to score each candidate by following content.
# TOC rows have almost no plain text in this window; real sections have many.
CONTENT_SCORE_WINDOW = 3_000

# Minimum content score to accept a candidate (filters pure TOC rows with
# only page numbers / empty cells following them).
MIN_CONTENT_SCORE = 80


def _is_cross_reference(html: str, match_start: int) -> bool:
    """Return True if the Item N match looks like a cross-reference."""
    before = html[max(0, match_start - XREF_LOOKBACK): match_start]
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


def _content_score(html: str, pos: int) -> int:
    """Return plain-text char count in the next CONTENT_SCORE_WINDOW HTML chars."""
    return len(to_plain_text(html[pos: pos + CONTENT_SCORE_WINDOW]).strip())


def find_heading_candidates(html: str) -> list[Candidate]:
    """Return Candidate list from heading-text detection (no anchors needed).

    For each item name, collects all occurrences that pass basic filters, then
    picks the one with the highest following-content score. This naturally
    prefers actual section headings over TOC rows, which have little or no
    content after them.
    """
    # best_per_item: item_name -> (content_score, abs_pos, plain_window)
    best_per_item: dict[str, tuple[int, int, str]] = {}

    for m in _HEADING_RE.finditer(html[MIN_OFFSET:]):
        abs_pos = m.start() + MIN_OFFSET

        plain_window = to_plain_text(html[abs_pos: abs_pos + 400])
        item_name = _parse_item_number(plain_window)
        if not item_name:
            continue

        if _is_cross_reference(html, abs_pos):
            continue

        if _preceding_block_distance(html, abs_pos) > 500:
            continue

        score = _content_score(html, abs_pos)
        if score < MIN_CONTENT_SCORE:
            continue

        prev_score, _, _ = best_per_item.get(item_name, (-1, 0, ""))
        if score > prev_score:
            best_per_item[item_name] = (score, abs_pos, plain_window)

    candidates: list[Candidate] = []
    for item_name, (_, abs_pos, plain_window) in best_per_item.items():
        boundary = _find_block_start(html, abs_pos)
        candidates.append(Candidate(
            anchor_id=f"heading_{item_name}",
            position=boundary,
            item_name=item_name,
            score=0.85,
            toc_label=None,
            section_text=plain_window,
            source="heading_text",
        ))

    # Sort by document position so structure_reconstructor sees them in order
    candidates.sort(key=lambda c: c.position)
    return candidates


def _find_block_start(html: str, pos: int, lookback: int = 500) -> int:
    """Walk back up to lookback chars to find the opening <div or <p tag."""
    snippet = html[max(0, pos - lookback): pos]
    m = None
    for cand in _BLOCK_TAG_RE.finditer(snippet):
        if not cand.group().startswith('</'):
            m = cand
    if m:
        return max(0, pos - lookback) + m.start()
    return pos
