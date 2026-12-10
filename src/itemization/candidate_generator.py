"""Candidate generation: find all Workiva section anchors and TOC labels.

Workiva iXBRL filings (the dominant format in this dataset) use a consistent
anchor scheme:
  - Section anchors:  <a id="s{32 hex chars}">
  - TOC links:        <a href="#s{32 hex chars}">page_number</a>

Strategy
--------
1. Find every section-anchor definition (<a id="s...">).
2. Scan the first TOC_SCAN_BYTES of the document for TOC href links.
   Each href lives in a table row; the sibling cell holds the section label.
3. Build toc_map: anchor_id → label_text.
4. For every anchor, extract a plain-text window following it
   (used by the scorer for heading detection).
"""
from __future__ import annotations
import re
from typing import Optional

import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from .models import Candidate
from .normalizer import to_plain_text

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Workiva anchor id pattern: lowercase or uppercase hex
_ANCHOR_DEF = re.compile(r'<a\s[^>]*\bid="(s[0-9A-Fa-f]{32})"[^>]*>', re.IGNORECASE)
# For BeautifulSoup find_all: match the href attribute VALUE only (not full attr syntax)
_ANCHOR_HREF_VALUE = re.compile(r'^#s[0-9A-Fa-f]{32}$', re.IGNORECASE)

# How many chars after an anchor to scan for the section heading
SECTION_TEXT_WINDOW = 500

# Only scan this many bytes from the start for TOC hrefs
TOC_SCAN_BYTES = 350_000


def find_anchor_positions(html: str) -> list[tuple[str, int]]:
    """Return [(anchor_id, char_position), ...] in document order."""
    return [(m.group(1), m.start()) for m in _ANCHOR_DEF.finditer(html)]


def build_toc_map(html: str) -> dict[str, str]:
    """Parse TOC table rows and return {anchor_id: label_text}.

    Each Workiva TOC row is a <tr> with two cells:
      <td>Section Label Text</td>
      <td><a href="#sXXXX">42</a></td>

    We use BeautifulSoup on only the first TOC_SCAN_BYTES to keep it fast.
    """
    snippet = html[:TOC_SCAN_BYTES]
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

        # Walk up to find the containing table row
        tr = a_tag.find_parent("tr")
        if not tr:
            # Fallback: look for label text in preceding sibling elements
            parent = a_tag.parent
            if parent:
                label = _extract_label_from_context(parent.get_text(" ", strip=True), a_tag.get_text(strip=True))
                if label:
                    toc_map[anchor_id] = label
            continue

        # Collect text from all cells that do NOT contain the href link
        label_parts: list[str] = []
        for cell in tr.find_all(["td", "th"]):
            if cell.find("a", href=True):
                continue
            cell_text = cell.get_text(" ", strip=True)
            if cell_text:
                label_parts.append(cell_text)

        if not label_parts:
            # Some TOCs put label and link in the same cell
            full_row_text = tr.get_text(" ", strip=True)
            page_num_text = a_tag.get_text(strip=True)
            label = _extract_label_from_context(full_row_text, page_num_text)
            if label:
                toc_map[anchor_id] = label
        else:
            label = " ".join(label_parts).strip()
            # Normalize non-breaking spaces and extra whitespace
            label = re.sub(r'[\xa0​]+', ' ', label)
            label = re.sub(r'\s+', ' ', label).strip()
            if label:
                toc_map[anchor_id] = label

    return toc_map


def _extract_label_from_context(full_text: str, page_num_text: str) -> str:
    """Remove page number from row text to get the label."""
    label = full_text
    # Remove the page number (trailing digits, possibly with leading dots or spaces)
    if page_num_text.strip().isdigit():
        label = re.sub(r'\s*\.?\s*' + re.escape(page_num_text.strip()) + r'\s*$', '', label)
    label = re.sub(r'[\xa0​]+', ' ', label)
    label = re.sub(r'\s+', ' ', label).strip()
    return label


def extract_section_text(html: str, anchor_pos: int) -> str:
    """Return plain text from SECTION_TEXT_WINDOW chars after anchor_pos."""
    snippet = html[anchor_pos: anchor_pos + SECTION_TEXT_WINDOW]
    return to_plain_text(snippet)


def generate_candidates(html: str) -> list[Candidate]:
    """Return all Workiva anchor candidates with TOC labels and section text."""
    anchor_positions = find_anchor_positions(html)
    toc_map = build_toc_map(html)

    candidates: list[Candidate] = []
    for anchor_id, pos in anchor_positions:
        section_text = extract_section_text(html, pos)
        candidates.append(Candidate(
            anchor_id=anchor_id,
            position=pos,
            toc_label=toc_map.get(anchor_id),
            section_text=section_text,
        ))

    return candidates
