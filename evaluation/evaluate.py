"""Corpus-level evaluation: compare prediction directory against reference directory.

Usage (Python):
    from evaluation.evaluate import run_evaluation
    metrics = run_evaluation(Path("outputs/predictions/v1"), Path("data/references"))

Usage (CLI):
    sec10k evaluate --predictions outputs/predictions/v1 --references data/references
"""
from __future__ import annotations
import json
from pathlib import Path

from .metrics import compute_metrics


def _load_dir(directory: Path) -> dict[str, str]:
    """Load all JSON files in a directory into one flat dict {accession#item: html}.

    Keys starting with "_" (pipeline metadata) are skipped.
    """
    merged: dict[str, str] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                merged.update({k: v for k, v in data.items()
                                if not k.startswith("_") and isinstance(v, str)})
        except Exception:
            continue
    return merged


def run_evaluation(
    predictions_dir: Path,
    references_dir: Path,
    per_item: bool = True,
) -> dict:
    """Load predictions and references, compute and return metrics dict."""
    preds = _load_dir(predictions_dir)
    refs = _load_dir(references_dir)

    metrics = compute_metrics(preds, refs)

    if not per_item and "per_item" in metrics:
        del metrics["per_item"]

    # Attach coverage breakdown: how many filings had each item predicted
    pred_filings = {k.split("#")[0] for k in preds}
    ref_filings = {k.split("#")[0] for k in refs if refs[k]}
    metrics["filing_coverage"] = {
        "ref_filings": len(ref_filings),
        "pred_filings": len(pred_filings),
        "filing_coverage_rate": len(pred_filings & ref_filings) / len(ref_filings) if ref_filings else 0.0,
    }

    return metrics
