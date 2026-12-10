"""Candidate scoring: assign canonical item names and confidence scores.

Three scoring passes, in order of confidence:

  1. Item-number regex   — "Item 1A" found in first 400 chars of section text.
     Score: 0.95.  Source: 'item_number'.

  2. TOC-label keyword   — section's TOC label matches a keyword in canonical_items.yaml.
     Score: 0.70 (exact keyword) or 0.60 (substring).  Source: 'toc_keyword'.

  3. Section-text keyword — same keyword matching but on the section's plain text.
     Score: 0.55.  Source: 'section_keyword'.

A candidate keeps only the highest-scoring assignment.
"""
from __future__ import annotations
import re
from typing import Optional

import yaml

from .models import Candidate, ITEM_NAMES

# ---------------------------------------------------------------------------
# Item-number regex
# ---------------------------------------------------------------------------

# Matches "Item 1", "Item 1A", "ITEM 1A.", "item  9b", etc.
# Captures: group(1)=number, group(2)=optional letter suffix
_ITEM_NUM_RE = re.compile(
    r'\bitem\s+(\d{1,2})\s*([abcABC]?)\b',
    re.IGNORECASE,
)

# How far into section_text to look for the item-number pattern
HEADING_SCAN_CHARS = 400


def _parse_item_number(text: str) -> Optional[str]:
    """Extract canonical item name from 'Item N[letter]' pattern."""
    m = _ITEM_NUM_RE.search(text[:HEADING_SCAN_CHARS])
    if not m:
        return None
    num = int(m.group(1))
    suffix = m.group(2).lower()

    if num == 1:
        if suffix == "a":
            return "item1a"
        if suffix == "b":
            return "item1b"
        if not suffix:
            return "item1"
    elif num == 7:
        if suffix == "a":
            return "item7a"
        if not suffix:
            return "item7"
    elif num == 9:
        if suffix == "a":
            return "item9a"
        if suffix == "b":
            return "item9b"
        if suffix == "c":
            return "item9c"
        if not suffix:
            return "item9"
    elif 2 <= num <= 16 and not suffix:
        return f"item{num}"

    return None


# ---------------------------------------------------------------------------
# Keyword tables (loaded from canonical_items.yaml)
# ---------------------------------------------------------------------------

def _load_keyword_map(config_path: str) -> dict[str, list[str]]:
    """Return {item_name: [keyword, ...]} from canonical_items.yaml."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {
        item: [kw.lower() for kw in meta.get("keywords", [])]
        for item, meta in cfg["items"].items()
    }


def _keyword_match(text: str, keyword_map: dict[str, list[str]]) -> Optional[tuple[str, float]]:
    """Return (item_name, score) for best keyword match, or None."""
    text_lower = text.lower()
    best_item: Optional[str] = None
    best_score: float = 0.0

    for item_name, keywords in keyword_map.items():
        for kw in keywords:
            if kw in text_lower:
                # Longer keyword = more discriminating → higher score
                score = 0.70 if len(kw) >= 10 else 0.60
                if score > best_score:
                    best_score = score
                    best_item = item_name
                break  # one keyword match per item is enough

    if best_item is None:
        return None
    return best_item, best_score


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class CandidateScorer:
    def __init__(self, config_path: str):
        self.keyword_map = _load_keyword_map(config_path)

    def score(self, candidate: Candidate) -> Candidate:
        """Assign item_name, score, and source to a candidate (in-place)."""
        # Pass 1a: item-number regex on section text
        item = _parse_item_number(candidate.section_text)
        if item:
            candidate.item_name = item
            candidate.score = 0.95
            candidate.source = "item_number"
            return candidate

        # Pass 1b: item-number regex on TOC label (some filings put "Item 1A." in TOC)
        if candidate.toc_label:
            item = _parse_item_number(candidate.toc_label)
            if item:
                candidate.item_name = item
                candidate.score = 0.90
                candidate.source = "toc_item_number"
                return candidate

        # Pass 2: keyword match on TOC label
        if candidate.toc_label:
            result = _keyword_match(candidate.toc_label, self.keyword_map)
            if result:
                candidate.item_name, candidate.score = result
                candidate.source = "toc_keyword"
                return candidate

        # Pass 3: keyword match on section text
        result = _keyword_match(candidate.section_text, self.keyword_map)
        if result:
            candidate.item_name, candidate.score = result
            candidate.source = "section_keyword"

        return candidate

    def score_all(self, candidates: list[Candidate]) -> list[Candidate]:
        return [self.score(c) for c in candidates]
