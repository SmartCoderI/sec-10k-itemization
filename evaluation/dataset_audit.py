"""Dataset audit: surface quality issues in filings and ground truth.

Checks performed
----------------
  filing_count         : total .txt files
  reference_count      : total reference .json files
  aligned_count        : files present in both
  filing_only          : in filings but not in references
  reference_only       : in references but not in filings
  empty_references     : reference files with {} (no items)
  workiva_count        : filings using Workiva iXBRL generator
  non_workiva_count    : filings using other generators
  avg_items_per_filing : average item count in non-empty references
  item_frequency       : count of each item name across all references
  empty_item_values    : references where specific item values are empty strings
"""
from __future__ import annotations
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional


_WORKIVA_PATTERN = re.compile(r'Workiva|wdesk', re.IGNORECASE)
_XBRL_PATTERN = re.compile(r'<XBRL>', re.IGNORECASE)


def _detect_generator(filing_path: Path) -> str:
    """Return 'workiva', 'xbrl_other', or 'plain' based on a quick header scan."""
    try:
        # Only read first 10KB for the generator comment
        with open(filing_path, encoding="utf-8", errors="replace") as f:
            head = f.read(10_000)
        if _WORKIVA_PATTERN.search(head):
            return "workiva"
        if _XBRL_PATTERN.search(head):
            return "xbrl_other"
        return "plain"
    except Exception:
        return "unknown"


def run_audit(
    filings_dir: Path,
    references_dir: Optional[Path] = None,
) -> dict:
    report: dict = {}

    # Filing inventory
    filing_stems = {p.stem for p in filings_dir.glob("*.txt")} if filings_dir.is_dir() else set()
    report["filing_count"] = len(filing_stems)

    # Reference inventory
    ref_stems: set[str] = set()
    ref_data: dict[str, dict] = {}
    if references_dir and references_dir.is_dir():
        for p in references_dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ref_stems.add(p.stem)
                ref_data[p.stem] = data
            except Exception:
                pass
    report["reference_count"] = len(ref_stems)

    # Alignment
    aligned = filing_stems & ref_stems
    report["aligned_count"] = len(aligned)
    report["filing_only_count"] = len(filing_stems - ref_stems)
    report["reference_only_count"] = len(ref_stems - filing_stems)

    # Reference quality
    empty_refs = [s for s, d in ref_data.items() if not d]
    report["empty_references"] = len(empty_refs)
    report["empty_reference_stems"] = sorted(empty_refs)

    # Item statistics
    item_counts: Counter = Counter()
    empty_values: Counter = Counter()
    items_per_filing: list[int] = []

    for stem, data in ref_data.items():
        if not data:
            continue
        items_per_filing.append(len(data))
        for key, val in data.items():
            item_name = key.split("#")[1] if "#" in key else key
            item_counts[item_name] += 1
            if not val:
                empty_values[item_name] += 1

    report["avg_items_per_filing"] = (
        round(sum(items_per_filing) / len(items_per_filing), 2) if items_per_filing else 0
    )
    report["item_frequency"] = dict(item_counts.most_common())
    report["empty_item_values"] = dict(empty_values.most_common())

    # Generator detection
    if filings_dir.is_dir():
        generators: Counter = Counter()
        for p in sorted(filings_dir.glob("*.txt")):
            generators[_detect_generator(p)] += 1
        report["generators"] = dict(generators)

    return report
