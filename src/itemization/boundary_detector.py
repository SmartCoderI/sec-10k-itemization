"""Boundary detection: slice HTML between consecutive section anchors.

For each item in the FilingStructure, the section content is the HTML
starting at that item's anchor tag (<a id="sXXXX">) and ending just before
the next item's anchor tag.  The last item extends to end-of-document.

The extracted slice always starts with <a id="sXXXX"> to match the reference
ground-truth format (which also starts at the anchor element).
"""
from __future__ import annotations
import re

from .models import FilingStructure


def detect_and_extract(html: str, structure: FilingStructure) -> dict[str, str]:
    """Return {item_name: html_slice} for every item in the structure."""
    items = structure.items  # [(item_name, anchor_id, position), ...] sorted by position
    if not items:
        return {}

    sections: dict[str, str] = {}
    for i, (item_name, anchor_id, pos) in enumerate(items):
        end_pos = items[i + 1][2] if i + 1 < len(items) else len(html)

        # Slice from anchor start to next anchor start, strip trailing whitespace
        raw_slice = html[pos:end_pos].rstrip()
        sections[item_name] = raw_slice

    return sections
