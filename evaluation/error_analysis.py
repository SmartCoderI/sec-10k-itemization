"""Error analysis: categorize V2 prediction failures against ground truth.

Produces a structured report of:
  - Missed items (item in GT but not in predictions)
  - Wrong items (item extracted but content wrong — low F1)
  - TOC leakage (extracted text is very short or contains only TOC)
  - Boundary errors (content mismatch despite correct item identification)
  - Format-stratified breakdown (s32 vs non-s32)

Usage:
    from evaluation.error_analysis import run_error_analysis
    report = run_error_analysis(
        predictions_dir=Path("stage2/predictions/v2"),
        references_dir=Path("stage2/ground_truth_2"),
        filings_dir=Path("stage2/folder_2"),
    )
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

from .metrics import token_f1, normalize
from .evaluate import _load_dir

_WORKIVA = re.compile(r'<a\s[^>]*\bid="s[0-9A-Fa-f]{32}"', re.IGNORECASE)

# Thresholds
F1_WRONG = 0.30       # F1 below this = "wrong content"
F1_PARTIAL = 0.70     # F1 below this = "partial / boundary error"
TOC_LEAK_CHARS = 300  # extracted text under this many chars = suspected TOC leakage


def _is_s32(filing_path: Path) -> bool:
    with open(filing_path, "rb") as f:
        chunk = f.read(500_000).decode("utf-8", errors="replace")
    return bool(_WORKIVA.search(chunk))


def run_error_analysis(
    predictions_dir: Path,
    references_dir: Path,
    filings_dir: Path,
) -> dict:
    """Analyse prediction errors and return a structured report dict."""
    preds = _load_dir(predictions_dir)
    refs = _load_dir(references_dir)

    # Build accession→format map
    format_map: dict[str, str] = {}
    for f in sorted(filings_dir.glob("*.txt")):
        format_map[f.stem] = "s32" if _is_s32(f) else "non-s32"

    # Accessions present in references (non-empty GT)
    ref_accessions: set[str] = set()
    for key, val in refs.items():
        if val and val.strip():
            ref_accessions.add(key.split("#")[0])

    buckets: dict[str, list[dict]] = defaultdict(list)
    per_item_miss: dict[str, int] = defaultdict(int)
    per_item_wrong: dict[str, int] = defaultdict(int)
    per_item_partial: dict[str, int] = defaultdict(int)
    per_item_ok: dict[str, int] = defaultdict(int)

    for accession in sorted(ref_accessions):
        fmt = format_map.get(accession, "unknown")
        ref_items = {k.split("#")[1]: v for k, v in refs.items()
                     if k.startswith(accession + "#") and v and v.strip()}
        pred_items = {k.split("#")[1]: v for k, v in preds.items()
                      if k.startswith(accession + "#")}

        for item_name, ref_html in ref_items.items():
            if item_name not in pred_items:
                per_item_miss[item_name] += 1
                buckets["missed"].append({
                    "accession": accession,
                    "item": item_name,
                    "format": fmt,
                    "ref_chars": len(ref_html),
                })
                continue

            pred_html = pred_items[item_name]
            scores = token_f1(pred_html, ref_html)
            f1 = scores["f1"]
            pred_plain = normalize(pred_html)

            if f1 < F1_WRONG:
                per_item_wrong[item_name] += 1
                toc_leak = len(pred_plain) < TOC_LEAK_CHARS
                buckets["wrong"].append({
                    "accession": accession,
                    "item": item_name,
                    "format": fmt,
                    "f1": round(f1, 3),
                    "precision": round(scores["precision"], 3),
                    "recall": round(scores["recall"], 3),
                    "pred_chars": len(pred_plain),
                    "toc_leak_suspected": toc_leak,
                })
            elif f1 < F1_PARTIAL:
                per_item_partial[item_name] += 1
                buckets["partial"].append({
                    "accession": accession,
                    "item": item_name,
                    "format": fmt,
                    "f1": round(f1, 3),
                    "precision": round(scores["precision"], 3),
                    "recall": round(scores["recall"], 3),
                })
            else:
                per_item_ok[item_name] += 1

    # Summary stats
    total_pairs = sum(len(v) for v in [
        buckets["missed"], buckets["wrong"], buckets["partial"]
    ]) + sum(per_item_ok.values())

    # Format breakdown
    fmt_counts: dict[str, dict[str, int]] = {"s32": defaultdict(int), "non-s32": defaultdict(int)}
    for b in buckets["missed"] + buckets["wrong"] + buckets["partial"]:
        fmt_counts[b.get("format", "unknown")]["errors"] += 1
    s32_ok = sum(1 for b in buckets.get("ok", []) if b.get("format") == "s32")

    report = {
        "summary": {
            "total_ref_pairs": total_pairs,
            "missed": len(buckets["missed"]),
            "wrong_content": len(buckets["wrong"]),
            "partial_boundary": len(buckets["partial"]),
            "correct": sum(per_item_ok.values()),
            "miss_rate": round(len(buckets["missed"]) / max(total_pairs, 1), 3),
            "error_rate": round(
                (len(buckets["missed"]) + len(buckets["wrong"])) / max(total_pairs, 1), 3
            ),
        },
        "per_item": {
            item: {
                "ok": per_item_ok[item],
                "partial": per_item_partial[item],
                "wrong": per_item_wrong[item],
                "missed": per_item_miss[item],
            }
            for item in sorted(
                set(per_item_ok) | set(per_item_miss) | set(per_item_wrong) | set(per_item_partial)
            )
        },
        "top_missed_items": sorted(
            per_item_miss.items(), key=lambda x: -x[1]
        )[:10],
        "top_wrong_items": sorted(
            per_item_wrong.items(), key=lambda x: -x[1]
        )[:10],
        "examples": {
            "missed": buckets["missed"][:5],
            "wrong": buckets["wrong"][:5],
            "partial": buckets["partial"][:5],
        },
    }
    return report
