"""Hand-specified causal graph between domains.

Each directed edge carries an interval [p_low, p_high] for the probability that stress in the
source domain propagates to the target domain. The values are author-specified, not learned.

Two edge sets are kept:

* ``PRE_REVISION_EDGES`` (7 edges): the graph used for the headline evaluation.
* ``REVISED_EDGES`` (8 edges): adds financial -> operational. This edge was added after the
  backtest outcomes had been seen (post-hoc: changed after observing outcomes). It is evaluated
  separately and never used for headline numbers.

Edge order is part of the model: it fixes the order of successors during path enumeration and
therefore the order of random draws in the Monte Carlo simulation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx

from uncertainty_reasoning.domains import Domain


@dataclass(frozen=True)
class CausalEdge:
    source: Domain
    target: Domain
    p_low: float
    p_high: float


_CYBER_OPERATIONAL = CausalEdge(Domain.CYBER, Domain.OPERATIONAL, 0.35, 0.65)
_OPERATIONAL_FINANCIAL = CausalEdge(Domain.OPERATIONAL, Domain.FINANCIAL, 0.25, 0.55)
_FINANCIAL_REGULATORY = CausalEdge(Domain.FINANCIAL, Domain.REGULATORY, 0.20, 0.45)
_AI_CYBER = CausalEdge(Domain.AI_SPECIFIC, Domain.CYBER, 0.30, 0.60)
_AI_OPERATIONAL = CausalEdge(Domain.AI_SPECIFIC, Domain.OPERATIONAL, 0.25, 0.50)
_CYBER_FINANCIAL = CausalEdge(Domain.CYBER, Domain.FINANCIAL, 0.15, 0.40)
_FINANCIAL_OPERATIONAL = CausalEdge(Domain.FINANCIAL, Domain.OPERATIONAL, 0.30, 0.60)
_STRATEGIC_FINANCIAL = CausalEdge(Domain.STRATEGIC, Domain.FINANCIAL, 0.20, 0.45)

PRE_REVISION_EDGES: tuple[CausalEdge, ...] = (
    _CYBER_OPERATIONAL,
    _OPERATIONAL_FINANCIAL,
    _FINANCIAL_REGULATORY,
    _AI_CYBER,
    _AI_OPERATIONAL,
    _CYBER_FINANCIAL,
    _STRATEGIC_FINANCIAL,
)

REVISED_EDGES: tuple[CausalEdge, ...] = (
    _CYBER_OPERATIONAL,
    _OPERATIONAL_FINANCIAL,
    _FINANCIAL_REGULATORY,
    _AI_CYBER,
    _AI_OPERATIONAL,
    _CYBER_FINANCIAL,
    _FINANCIAL_OPERATIONAL,
    _STRATEGIC_FINANCIAL,
)

GRAPHS: dict[str, tuple[CausalEdge, ...]] = {
    "pre_revision": PRE_REVISION_EDGES,
    "revised_post_hoc": REVISED_EDGES,
}


def build_graph(edges: Sequence[CausalEdge]) -> nx.DiGraph:
    """Directed graph with every domain as a node and edges inserted in the given order."""
    graph = nx.DiGraph()
    graph.add_nodes_from(Domain)
    for e in edges:
        if graph.has_edge(e.source, e.target):
            raise ValueError(f"duplicate edge {e.source.value}->{e.target.value}")
        if not 0.0 <= e.p_low <= e.p_high <= 1.0:
            raise ValueError(f"invalid probability interval on {e.source.value}->{e.target.value}")
        graph.add_edge(e.source, e.target, p_low=e.p_low, p_high=e.p_high)
    return graph


def enumerate_paths(
    graph: nx.DiGraph, start: Domain, max_depth: int
) -> list[tuple[tuple[Domain, ...], tuple[tuple[Domain, Domain], ...]]]:
    """All simple directed paths from ``start`` with 1..max_depth hops, in depth-first order.

    Successors are visited in edge-insertion order; a path is emitted before its extensions.
    """
    paths: list[tuple[tuple[Domain, ...], tuple[tuple[Domain, Domain], ...]]] = []

    def visit(
        node: Domain,
        visited: frozenset[Domain],
        nodes: tuple[Domain, ...],
        hops: tuple[tuple[Domain, Domain], ...],
    ) -> None:
        if len(hops) >= max_depth:
            return
        for nxt in graph.successors(node):
            if nxt in visited:
                continue
            new_nodes = (*nodes, nxt)
            new_hops = (*hops, (node, nxt))
            paths.append((new_nodes, new_hops))
            visit(nxt, visited | {nxt}, new_nodes, new_hops)

    visit(start, frozenset({start}), (start,), ())
    return paths
