# SEC 10-K Itemization

Automatically identifies, classifies, and extracts every Item section present in a complete SEC 10-K filing. Three algorithm versions allow direct experimental comparison on accuracy, cost, latency, coverage, and generalization.

## Overview

| Version | Strategy | Deterministic |
|---------|----------|---------------|
| V1 | Rule-based: Workiva anchor detection + item-number regex + keyword matching | Yes |
| V2 | V1 + fuzzy TOC matching, combined-item splitting, part-context scoring | Yes |
| V3 | V2 + LLM fallback for unresolved ambiguities | No (optional) |

**V1 results on 167 filings (folder_1):**
- Coverage: 58.9% · Token F1: 0.538 · Precision: 0.960 · Recall: 0.567

## Quickstart

```bash
# Install (requires uv)
uv venv && uv pip install -e ".[dev]"

# Extract one filing
sec10k inspect path/to/filing.txt

# Run V1 on a directory
sec10k extract --filings /path/to/folder_1 --output outputs/predictions --version v1

# Evaluate against ground truth
sec10k evaluate --predictions outputs/predictions/v1 --references /path/to/ground_truth_1 --per-item

# Audit dataset
sec10k audit --filings /path/to/folder_1 --references /path/to/ground_truth_1
```

## Project Structure

```
sec-10k-itemization/
├── configs/
│   ├── canonical_items.yaml   # Item definitions, keywords, regex patterns
│   ├── v1.yaml                # V1 configuration
│   ├── v2.yaml                # V2 configuration
│   └── v3.yaml                # V3 configuration
├── src/itemization/
│   ├── models.py              # Shared data models
│   ├── edgar_parser.py        # SGML envelope → HTML extraction
│   ├── normalizer.py          # iXBRL tag stripping, entity decoding
│   ├── candidate_generator.py # Workiva anchor discovery + TOC parsing
│   ├── candidate_scorer.py    # Item-number regex + keyword scoring
│   ├── structure_reconstructor.py  # Global ordering + deduplication
│   ├── boundary_detector.py   # Anchor-to-anchor HTML slicing
│   ├── extractor.py           # Per-filing orchestrator
│   ├── serializer.py          # JSON output
│   ├── pipeline.py            # Batch runner
│   └── cli.py                 # CLI entry point
├── evaluation/
│   ├── metrics.py             # Token F1, exact match, coverage
│   ├── evaluate.py            # Corpus-level evaluation
│   └── dataset_audit.py       # Data quality checks
├── outputs/                   # gitignored
│   ├── predictions/           # {version}/{accession}.json
│   └── metrics/               # evaluation JSON reports
└── pyproject.toml
```

## Pipeline Architecture

```
EDGAR .txt filing
  ↓ edgar_parser       — extract 10-K HTML from SGML envelope
  ↓ candidate_generator — find Workiva anchors + build TOC map
  ↓ candidate_scorer    — assign item names (item_number > toc_keyword > section_keyword)
  ↓ structure_reconstructor — deduplicate, order, apply position filter
  ↓ boundary_detector   — slice HTML between consecutive anchors
  ↓ serializer          — write {accession#item: html} JSON
```

## Output Format

Each prediction file mirrors the reference ground truth:

```json
{
  "0000063908-20-000022#item1":  "<a id=\"sF57...\"></a><div>...",
  "0000063908-20-000022#item1a": "<a id=\"s13E...\"></a><div>...",
  ...
}
```

## Evaluation

Comparison is done on **normalized plain text** (HTML tags stripped, entities decoded) to account for entity-encoding differences between the raw filing and the scraped reference.

```bash
sec10k evaluate \
  --predictions outputs/predictions/v1 \
  --references  /path/to/ground_truth_1 \
  --per-item \
  --output outputs/metrics/v1.json
```

## Data Notes

- Dataset: 167 EDGAR 10-K filings (2020), all Workiva iXBRL format
- 34/167 reference files are empty `{}` (scraping gaps — excluded from evaluation)
- Reference values were scraped from EDGAR viewer (HTML entities decoded)
- Evaluation normalizes both sides before comparison
