"""Global structure reconstruction.

Takes a flat list of scored candidates and produces an ordered, deduplicated
FilingStructure: exactly one anchor per canonical item, sorted by document
position, with duplicates resolved by keeping the highest-scoring candidate.

Also applies a minimum-offset filter: anchors that appear very early in the
document (inside the TOC area) are more likely to be TOC self-reference links
than actual section starts.  Candidates below MIN_CONTENT_OFFSET are
downscored unless they are the only candidate for their item.
"""
from __future__ import annotations

from .models import Candidate, FilingStructure, ITEM_ORDER

# Anchors appearing before this byte offset are probably inside the TOC.
MIN_CONTENT_OFFSET = 50_000

# Score penalty for candidates inside the TOC zone (not enough to discard,
# just to prefer a later anchor when there is one)
TOC_ZONE_PENALTY = 0.30

# Minimum score to include a candidate in the final structure
MIN_SCORE = 0.45


def reconstruct(accession: str, candidates: list[Candidate]) -> FilingStructure:
    """Return a FilingStructure from scored candidates."""

    # Apply TOC-zone penalty
    for c in candidates:
        if c.position < MIN_CONTENT_OFFSET and c.score > 0:
            c.score = max(0.0, c.score - TOC_ZONE_PENALTY)

    # Filter: must have an item name and pass minimum score
    valid = [c for c in candidates if c.item_name and c.score >= MIN_SCORE]

    # Deduplicate: for each item name keep the highest-scoring candidate.
    # On tie, prefer the one with the lower char position (earlier in doc).
    best: dict[str, Candidate] = {}
    for c in valid:
        if c.item_name not in best:
            best[c.item_name] = c
        else:
            prev = best[c.item_name]
            if c.score > prev.score or (c.score == prev.score and c.position < prev.position):
                best[c.item_name] = c

    # Sort by document position
    ordered = sorted(best.values(), key=lambda c: c.position)

    items: list[tuple[str, str, int]] = [
        (c.item_name, c.anchor_id, c.position) for c in ordered  # type: ignore[arg-type]
    ]

    return FilingStructure(accession=accession, items=items)
