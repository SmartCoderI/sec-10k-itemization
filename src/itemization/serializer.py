"""Output serialization: write ExtractionResult to JSON files.

Output format mirrors the reference ground truth:
  { "{accession}#{item_name}": "<html content>", ... }

Each filing produces one JSON file named {accession}.json.
"""
from __future__ import annotations
import json
from pathlib import Path

from .models import ExtractionResult


def write_result(result: ExtractionResult, output_dir: Path) -> Path:
    """Serialize a single ExtractionResult to {output_dir}/{accession}.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{result.accession}.json"
    payload = result.to_output_dict()
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=None), encoding="utf-8")
    return out_path


def load_result(path: Path) -> dict[str, str]:
    """Load a prediction JSON as {accession#item: html}."""
    return json.loads(path.read_text(encoding="utf-8"))
