"""Output serialization: write ExtractionResult to JSON files.

Output format mirrors the reference ground truth:
  { "{accession}#{item_name}": "<html content>", ..., "_meta": {...} }

Keys starting with "_" are pipeline metadata and are skipped by the evaluator.
Each filing produces one JSON file named {accession}.json.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional

from .models import ExtractionResult, ITEM_NAMES, _REQUIRED_ITEMS_SET


def write_result(
    result: ExtractionResult,
    output_dir: Path,
    version: str = "unknown",
    latency_s: Optional[float] = None,
) -> Path:
    """Serialize a single ExtractionResult to {output_dir}/{accession}.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{result.accession}.json"
    payload = result.to_output_dict()

    # Compute per-item status
    extracted = set(result.sections.keys())
    required_missing = sorted(_REQUIRED_ITEMS_SET - extracted)
    all_missing = sorted(set(ITEM_NAMES) - extracted)

    meta: dict = {
        "version": version,
        "items_extracted": sorted(extracted),
        "items_missing_required": required_missing,
        "items_missing_all": all_missing,
        "n_extracted": len(extracted),
        "warnings": result.warnings,
    }
    if latency_s is not None:
        meta["latency_s"] = latency_s

    payload["_meta"] = meta
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=None), encoding="utf-8")
    return out_path


def load_result(path: Path) -> dict[str, str]:
    """Load a prediction JSON as {accession#item: html}, stripping _meta keys."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}
