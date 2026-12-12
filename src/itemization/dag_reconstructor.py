"""DAG-based structure reconstruction for V2 and V3.

Builds a directed acyclic graph (DAG) over scored candidates and finds the
maximum-weight path, replacing the greedy per-item deduplication used in V1's
structure_reconstructor.

DAG design
----------
  Node  — each scored candidate (or group of combined-item candidates sharing
           the same anchor) becomes a node.

           Single-item node : one Candidate, item_order_lo == item_order_hi.
           Multi-label node : a group of candidates from a combined TOC label
                              (e.g. "Items 7 and 7A") that all share the same
                              anchor_id and source="combined_item".  The node
                              spans [item_order_lo, item_order_hi] and, when
                              selected, emits every label in the group.

           Weight = max candidate confidence score in the node.

  Edge  — v -> u exists when both hold simultaneously:
           (1) u.item_order_lo > v.item_order_hi   (canonical order, no overlap)
           (2) u.position > v.position              (document order)

  SOURCE — virtual entry node (item_order -1, position -1, score 0).
  SINK   — virtual exit node  (item_order max+1, score 0).

  Edge weight — 0 normally; small negative penalty when two adjacent nodes
                are suspiciously close in the document (< MIN_SECTION_GAP
                bytes), which is characteristic of consecutive TOC rows.

Algorithm: longest path in DAG via topological-order DP — O(V + E), V <= ~200.

Combined-item handling
----------------------
_expand_combined_candidates() (v2_extractor) produces multiple Candidate
objects — one per item — that share the same anchor_id, position, and
source="combined_item".  _build_nodes() groups them into a single multi-label
node.  Selecting that node on the path emits ALL their item labels; the node
blocks the entire item-order range [lo, hi] so none of them can be re-covered
by another node downstream.  No special-case edge rule is needed.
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
    __slots__ = ("idx", "candidates", "item_order_lo", "item_order_hi", "position", "score")

    def __init__(
        self,
        idx: int,
        candidates: list[Candidate],
        item_order_lo: int,
        item_order_hi: int,
        position: int,
        score: float,
    ) -> None:
        self.idx = idx
        self.candidates = candidates        # empty for SOURCE/SINK
        self.item_order_lo = item_order_lo  # lowest item covered (incoming-edge bound)
        self.item_order_hi = item_order_hi  # highest item covered (outgoing-edge bound)
        self.position = position
        self.score = score


def _build_nodes(candidates: list[Candidate]) -> list[_Node]:
    """Build [SOURCE, ...candidate nodes..., SINK] in topological order.

    Combined-item candidates (source='combined_item') that share an anchor_id
    are merged into a single multi-label node spanning their item-order range.
    """
    combined: dict[str, list[Candidate]] = {}
    regular: list[Candidate] = []

    for c in candidates:
        if not c.item_name or c.score < MIN_SCORE or c.item_name not in ITEM_ORDER:
            continue
        if c.source == "combined_item":
            combined.setdefault(c.anchor_id, []).append(c)
        else:
            regular.append(c)

    nodes: list[_Node] = []

    # One node per regular candidate
    for c in regular:
        order = ITEM_ORDER[c.item_name]
        nodes.append(_Node(0, [c], order, order, c.position, c.score))

    # One node per combined group, spanning [min_order, max_order]
    for group in combined.values():
        group.sort(key=lambda c: ITEM_ORDER[c.item_name])
        order_lo = ITEM_ORDER[group[0].item_name]
        order_hi = ITEM_ORDER[group[-1].item_name]
        nodes.append(_Node(
            0, group, order_lo, order_hi,
            group[0].position,
            max(c.score for c in group),
        ))

    # Sort by (item_order_lo, position) gives topological order for the DP.
    nodes.sort(key=lambda n: (n.item_order_lo, n.position))

    source = _Node(0, [], _SOURCE_ORDER, _SOURCE_ORDER, -1, 0.0)
    sink   = _Node(0, [], _SINK_ORDER,   _SINK_ORDER,   10 ** 9, 0.0)
    nodes  = [source] + nodes + [sink]

    for i, nd in enumerate(nodes):
        nd.idx = i

    return nodes


# ---------------------------------------------------------------------------
# Edge rules
# ---------------------------------------------------------------------------

def _can_connect(v: _Node, u: _Node) -> bool:
    """True if a directed edge v -> u is valid in the DAG.

    The item-order range of u must start strictly above the range of v —
    this single rule handles both regular nodes and multi-label combined nodes
    without any special case.
    """
    if u.item_order_lo <= v.item_order_hi:
        return False
    # For two real nodes, document position must also be strictly increasing.
    if v.candidates and u.candidates:
        return u.position > v.position
    # SOURCE -> candidate, candidate -> SINK, SOURCE -> SINK: always valid.
    return True


def _edge_weight(v: _Node, u: _Node) -> float:
    """Small negative weight when adjacent nodes are suspiciously close."""
    if not v.candidates or not u.candidates:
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

    source_idx = 0      # SOURCE is always first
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

    # Backtrack from SINK; multi-label nodes emit all their candidates.
    # Reverse the group so that after path.reverse() they appear in
    # ascending item_order (the group itself is sorted ascending in _build_nodes).
    path: list[Candidate] = []
    cur = sink_idx
    while cur != source_idx and cur >= 0:
        nd = nodes[cur]
        path.extend(reversed(nd.candidates))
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
