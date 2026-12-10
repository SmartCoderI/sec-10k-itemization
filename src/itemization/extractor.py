"""Per-filing extraction orchestrator.

Ties together all pipeline stages for a single filing:
  edgar_parser → candidate_generator → candidate_scorer
  → structure_reconstructor → boundary_detector → ExtractionResult

V2 and V3 override or extend this by subclassing or by injecting enhanced
components via the `version` argument.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from .edgar_parser import extract_10k
from .candidate_generator import generate_candidates
from .candidate_scorer import CandidateScorer
from .structure_reconstructor import reconstruct
from .boundary_detector import detect_and_extract
from .models import ExtractionResult, FilingStructure

_DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "configs" / "canonical_items.yaml"


def extract_filing(
    path: Path,
    config_path: Optional[Path] = None,
    min_content_offset: int = 50_000,
) -> Optional[ExtractionResult]:
    """Extract all 10-K sections from a single EDGAR submission file.

    Returns None if the file contains no 10-K document.
    """
    cfg = config_path or _DEFAULT_CONFIG

    # 1. Parse EDGAR envelope → HTML
    result = extract_10k(path)
    if result is None:
        return None
    accession, html = result

    warnings: list[str] = []

    # 2. Generate candidates (anchor discovery + TOC map)
    candidates = generate_candidates(html)
    if not candidates:
        warnings.append("no_workiva_anchors")

    # 3. Score candidates
    scorer = CandidateScorer(str(cfg))
    scored = scorer.score_all(candidates)

    # 4. Reconstruct global structure
    structure = reconstruct(accession, scored)
    if not structure.items:
        warnings.append("no_items_resolved")

    # 5. Detect boundaries and extract HTML slices
    sections = detect_and_extract(html, structure)

    return ExtractionResult(
        accession=accession,
        sections=sections,
        structure=structure,
        warnings=warnings,
    )
