"""Shared data models for all pipeline versions."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

# Canonical ordering matches SEC 10-K structure.
ITEM_NAMES: list[str] = [
    "item1", "item1a", "item1b",
    "item2", "item3", "item4",
    "item5", "item6",
    "item7", "item7a", "item8",
    "item9", "item9a", "item9b", "item9c",
    "item10", "item11", "item12", "item13", "item14",
    "item15", "item16",
    "crossReference", "signatures",
]

ITEM_ORDER: dict[str, int] = {name: i for i, name in enumerate(ITEM_NAMES)}

# Required items: expected in every 10-K (absence triggers LLM in V3 and flags in status)
_REQUIRED_ITEMS_SET: frozenset[str] = frozenset([
    "item1", "item1a", "item2", "item3", "item4",
    "item5", "item7", "item8",
    "item9", "item9a", "item9b",
    "item10", "item11", "item12", "item13", "item14",
    "item15", "signatures",
])

ITEM_PART: dict[str, int] = {
    "item1": 1, "item1a": 1, "item1b": 1, "item2": 1, "item3": 1, "item4": 1,
    "item5": 2, "item6": 2, "item7": 2, "item7a": 2, "item8": 2,
    "item9": 2, "item9a": 2, "item9b": 2, "item9c": 2,
    "item10": 3, "item11": 3, "item12": 3, "item13": 3, "item14": 3,
    "item15": 4, "item16": 4,
}


@dataclass
class Candidate:
    """A potential section-start anchor extracted from the filing HTML."""
    anchor_id: str
    position: int               # char offset of <a id="..."> in the HTML string
    item_name: Optional[str] = None
    score: float = 0.0
    toc_label: Optional[str] = None
    section_text: str = ""      # first N chars of plain text following the anchor
    source: str = ""            # 'item_number' | 'toc_keyword' | 'section_keyword'


@dataclass
class FilingStructure:
    """Resolved, ordered mapping of item names to their anchor positions."""
    accession: str
    # Each entry: (item_name, anchor_id, char_position)
    items: list[tuple[str, str, int]] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class ExtractionResult:
    """Final per-filing extraction output."""
    accession: str
    sections: dict[str, str]        # item_name → raw HTML slice
    structure: FilingStructure
    warnings: list[str] = field(default_factory=list)

    def to_output_dict(self) -> dict[str, str]:
        """Format as the reference JSON: '{accession}#{item}' → html."""
        return {f"{self.accession}#{k}": v for k, v in self.sections.items()}
