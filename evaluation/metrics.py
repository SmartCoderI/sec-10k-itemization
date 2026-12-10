"""Evaluation metrics for 10-K section extraction.

Because the ground truth was scraped from the EDGAR HTML viewer (which decoded
HTML entities and may differ slightly from the raw file), we compare on
*normalized plain text*, not raw HTML.

Metrics
-------
  exact_match        : fraction of (filing, item) pairs with identical normalized text
  token_f1           : token-level precision/recall/F1 (macro-average over items)
  coverage           : fraction of reference items that the system produced any output for
  item_coverage      : per-item fraction of filings where the item was extracted
"""
from __future__ import annotations
import re
from collections import Counter, defaultdict
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from itemization.normalizer import normalize_for_comparison


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize(html: str) -> str:
    """Normalize HTML to plain text for metric computation."""
    return normalize_for_comparison(html)


def tokenize(text: str) -> list[str]:
    """Split normalized text into tokens."""
    return re.findall(r'\b\w+\b', text.lower())


# ---------------------------------------------------------------------------
# Per-pair metrics
# ---------------------------------------------------------------------------

def exact_match(pred_html: str, ref_html: str) -> bool:
    return normalize(pred_html) == normalize(ref_html)


def token_f1(pred_html: str, ref_html: str) -> dict[str, float]:
    """Compute token-level precision, recall, F1 between pred and ref."""
    pred_tokens = Counter(tokenize(normalize(pred_html)))
    ref_tokens = Counter(tokenize(normalize(ref_html)))

    if not ref_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0} if not pred_tokens else {"precision": 0.0, "recall": 1.0, "f1": 0.0}
    if not pred_tokens:
        return {"precision": 1.0, "recall": 0.0, "f1": 0.0}

    common = sum((pred_tokens & ref_tokens).values())
    precision = common / sum(pred_tokens.values())
    recall = common / sum(ref_tokens.values())
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Corpus-level metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    predictions: dict[str, str],   # {accession#item: html}
    references: dict[str, str],     # {accession#item: html}
) -> dict:
    """
    Compute all metrics given flat prediction and reference dicts.

    Keys that are present in references but not predictions count as misses.
    Keys present in predictions but not references are ignored.
    Empty-string references (e.g. signatures) are excluded from scoring.
    """
    # Filter out empty-string references
    ref_filtered = {k: v for k, v in references.items() if v.strip()}

    n_ref = len(ref_filtered)
    if n_ref == 0:
        return {"summary": {"n_reference": 0, "coverage": 0.0, "exact_match": 0.0, "token_f1": 0.0}}

    em_scores: list[float] = []
    f1_scores: list[float] = []
    per_item: dict[str, list[float]] = defaultdict(list)
    covered = 0

    for key, ref_html in ref_filtered.items():
        item_name = key.split("#")[1] if "#" in key else key
        pred_html = predictions.get(key, "")

        if pred_html.strip():
            covered += 1
            em = float(exact_match(pred_html, ref_html))
            tf = token_f1(pred_html, ref_html)["f1"]
        else:
            em = 0.0
            tf = 0.0

        em_scores.append(em)
        f1_scores.append(tf)
        per_item[item_name].append(tf)

    # Per-item summary
    per_item_summary: dict[str, dict] = {}
    for item, scores in per_item.items():
        # Also count how many filings had this item in the reference
        ref_count = sum(1 for k in ref_filtered if k.split("#")[1] == item)
        pred_count = sum(1 for k in ref_filtered if k.split("#")[1] == item and predictions.get(k, "").strip())
        per_item_summary[item] = {
            "ref_count": ref_count,
            "pred_count": pred_count,
            "coverage": pred_count / ref_count if ref_count else 0.0,
            "token_f1": sum(scores) / len(scores) if scores else 0.0,
        }

    return {
        "summary": {
            "n_reference": n_ref,
            "n_predicted": covered,
            "coverage": covered / n_ref,
            "exact_match": sum(em_scores) / len(em_scores),
            "token_f1": sum(f1_scores) / len(f1_scores),
            "token_precision": sum(token_f1(predictions.get(k, ""), v)["precision"] for k, v in ref_filtered.items()) / n_ref,
            "token_recall": sum(token_f1(predictions.get(k, ""), v)["recall"] for k, v in ref_filtered.items()) / n_ref,
        },
        "per_item": per_item_summary,
    }
