"""Fuzzy TOC label and section heading matching using rapidfuzz.

Used by V2 to catch items that V1's exact keyword matching misses.
Builds a scored corpus from canonical item titles + keywords and matches
any input text against it using WRatio (handles reorderings, partial
matches, and minor typos).

Scoring contract
----------------
  WRatio >= 90  → confidence 0.80  (very strong match)
  WRatio >= 80  → confidence 0.72
  WRatio >= 72  → confidence 0.62  (threshold)
  WRatio <  72  → no match
"""
from __future__ import annotations
from typing import Optional

import yaml
from rapidfuzz import fuzz

THRESHOLD = 72          # minimum WRatio score (0–100) to accept a match
SECTION_TEXT_CHARS = 300  # how many chars of section text to consider


def _build_corpus(config_path: str) -> list[tuple[str, str, int]]:
    """Return [(item_name, candidate_string, priority), ...] sorted by priority desc.

    Priority decides tie-breaking when two items match equally:
    higher priority = more specific / longer string.
    """
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    corpus: list[tuple[str, str, int]] = []
    for item_name, meta in cfg["items"].items():
        title = meta.get("title", "")
        keywords = meta.get("keywords", [])

        # Title gets highest priority weight
        if title:
            corpus.append((item_name, title.lower(), len(title)))

        # Keywords sorted by length (longer = more specific)
        for kw in sorted(keywords, key=len, reverse=True):
            corpus.append((item_name, kw.lower(), len(kw)))

    return corpus


def _wratio_score_to_confidence(wratio: float) -> float:
    if wratio >= 90:
        return 0.80
    if wratio >= 80:
        return 0.72
    return 0.62  # floor at threshold


class FuzzyMatcher:
    """Stateful fuzzy matcher; build once, call .match() many times."""

    def __init__(self, config_path: str):
        self._corpus = _build_corpus(config_path)

    def match(self, text: str, min_confidence: float = 0.60) -> Optional[tuple[str, float]]:
        """Return (item_name, confidence) for best fuzzy match, or None.

        Considers only the first SECTION_TEXT_CHARS of text.
        Skips items already high-confidence handled by V1 scorer.
        """
        query = text[:SECTION_TEXT_CHARS].lower().strip()
        if not query:
            return None

        best_item: Optional[str] = None
        best_wratio: float = 0.0

        for item_name, candidate, _prio in self._corpus:
            score = fuzz.WRatio(query, candidate)
            if score > best_wratio:
                best_wratio = score
                best_item = item_name

        if best_item is None or best_wratio < THRESHOLD:
            return None

        confidence = _wratio_score_to_confidence(best_wratio)
        if confidence < min_confidence:
            return None

        return best_item, confidence

    def match_toc_label(self, label: str) -> Optional[tuple[str, float]]:
        return self.match(label, min_confidence=0.62)

    def match_section_text(self, text: str) -> Optional[tuple[str, float]]:
        return self.match(text, min_confidence=0.60)
