"""DAG-based structure reconstruction for V2 and V3.

Builds a directed acyclic graph (DAG) over scored candidates and finds the
maximum-weight path, replacing the greedy per-item deduplication used in V1's
structure_reconstructor.

DAG design
----------
  Node  — each scored candidate with a known item_name becomes a node.
           Weight = candidate confidence score from the V2 scoring pipeline.

  Edge  — v -> u exists when both hold simultaneously:
           (1) ITEM_ORDER[u.item_name] > ITEM_ORDER[v.item_name]  (canonical order)
           (2) u.position > v.position                            (document order)

  SOURCE — virtual entry node (item_order -1, position -1, score 0).
  SINK   — virtual exit node  (item_order max+1, score 0).

  Edge weight — 0 normally; small negative penalty when two adjacent candidates
                are suspiciously close in the document (< MIN_SECTION_GAP bytes),
                which is characteristic of consecutive TOC rows rather than real
                section headings.

Algorithm: longest path in DAG via topological-order DP — O(V + E), V <= ~200.

Missing items are handled naturally: items with no valid candidates are simply
absent from the returned FilingStructure.  Combined items (source="combined_item")
share the same anchor position; the edge condition is relaxed for them so both
can appear consecutively on the path.
"""
from __future__ import annotations
from typing import Optional

from .models import Candidate, FilingStructure, ITEM_ORDER, ITEM_NAMES

# Thresholds (kept in sync with structure_reconstructor.py)
MIN_SCORE = 0.45
MIN_CONTENT_OFFSET = 50_000
TOC_ZONE_PENALTY = 0.30

# Edge weight parameters
MIN_SECTION_GAP = 500       # bytes; gaps smaller than this are penalised
EDGE_GAP_PENALTY = 0.10     # deducted from path score for a suspiciously small gap

_SOURCE_ORDER = -1
_SINK_ORDER = len(ITEM_NAMES) + 1   # > any valid ITEM_ORDER value (0 … len-1)


# ---------------------------------------------------------------------------
# Internal node representation
# ---------------------------------------------------------------------------

class _Node:
    __slots__ = ("idx", "candidate", "item_order", "position", "score")

    def __init__(
        self,
        idx: int,
        candidate: Optional[Candidate],
        item_order: int,
        position: int,
        score: float,
    ) -> None:
        self.idx = idx
        self.candidate = candidate
        self.item_order = item_order
        self.position = position
        self.score = score


def _build_nodes(candidates: list[Candidate]) -> list[_Node]:
    """Build [SOURCE, ...candidate nodes..., SINK] in topological order."""
    nodes: list[_Node] = []
    for c in candidates:
        if c.item_name and c.score >= MIN_SCORE and c.item_name in ITEM_ORDER:
            nodes.append(_Node(
                idx=0,
                candidate=c,
                item_order=ITEM_ORDER[c.item_name],
                position=c.position,
                score=c.score,
            ))

    # Sort by (item_order, position) gives topological order for the DP.
    nodes.sort(key=lambda n: (n.item_order, n.position))

    source = _Node(0, None, _SOURCE_ORDER, -1, 0.0)
    sink = _Node(0, None, _SINK_ORDER, 10 ** 9, 0.0)
    nodes = [source] + nodes + [sink]

    for i, nd in enumerate(nodes):
        nd.idx = i

    return nodes


# ---------------------------------------------------------------------------
# Edge rules
# ---------------------------------------------------------------------------

def _can_connect(v: _Node, u: _Node) -> bool:
    """True if a directed edge v -> u is valid in the DAG."""
    # Canonical order must be strictly increasing.
    if u.item_order <= v.item_order:
        return False

    # For two real candidates, document position must also be strictly increasing.
    # Exception: combined-item pairs (e.g. "Items 7 and 7A") share the same anchor
    # position; allow equal position when both originate from that expansion.
    if v.candidate is not None and u.candidate is not None:
        if v.position == u.position:
            return (
                v.candidate.source == "combined_item"
                and u.candidate.source == "combined_item"
            )
        return u.position > v.position

    # SOURCE -> candidate, candidate -> SINK, or SOURCE -> SINK: always valid.
    return True


def _edge_weight(v: _Node, u: _Node) -> float:
    """Small negative weight when adjacent items are suspiciously close."""
    if v.candidate is None or u.candidate is None:
        return 0.0
    gap = u.position - v.position
    return -EDGE_GAP_PENALTY if 0 < gap < MIN_SECTION_GAP else 0.0


# ---------------------------------------------------------------------------
# Longest-path solver
# ---------------------------------------------------------------------------

def _longest_path(nodes: list[_Node]) -> list[Candidate]:
    """DP longest path in topological order; returns selected Candidates."""
    n = len(nodes)
    NEG_INF = float("-inf")
    dp = [NEG_INF] * n
    prev = [-1] * n

    source_idx = 0      # SOURCE is always first after sort + prepend
    sink_idx = n - 1    # SINK is always last

    dp[source_idx] = 0.0

    for i in range(n):
        if dp[i] == NEG_INF:
            continue
        v = nodes[i]
        for j in range(i + 1, n):
            u = nodes[j]
            if not _can_connect(v, u):
                continue
            new_score = dp[i] + u.score + _edge_weight(v, u)
            if new_score > dp[j]:
                dp[j] = new_score
                prev[j] = i

    # Backtrack from SINK to recover the selected candidates.
    path: list[Candidate] = []
    cur = sink_idx
    while cur != source_idx and cur >= 0:
        nd = nodes[cur]
        if nd.candidate is not None:
            path.append(nd.candidate)
        cur = prev[cur]

    path.reverse()
    return path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reconstruct_dag(accession: str, candidates: list[Candidate]) -> FilingStructure:
    """Max-weight DAG path reconstruction; drop-in for reconstruct() in V2/V3.

    V1 continues using structure_reconstructor.reconstruct() unchanged.
    """
    # Apply TOC-zone score penalty in-place (identical to structure_reconstructor).
    for c in candidates:
        if c.position < MIN_CONTENT_OFFSET and c.score > 0:
            c.score = max(0.0, c.score - TOC_ZONE_PENALTY)

    selected = _longest_path(_build_nodes(candidates))
    selected.sort(key=lambda c: c.position)

    items: list[tuple[str, str, int]] = [
        (c.item_name, c.anchor_id, c.position) for c in selected  # type: ignore[arg-type]
    ]
    return FilingStructure(accession=accession, items=items)
