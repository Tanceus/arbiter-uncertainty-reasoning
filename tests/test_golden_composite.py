"""Connectivity weights, composite interval and the active-chain rule equal the goldens."""

from __future__ import annotations

from tests.conftest import GOLDEN_GRAPHS, load_golden
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph import build_graph
from uncertainty_reasoning.propagation import compute_composite, connectivity_weights, is_active
from uncertainty_reasoning.simulation import CascadeChain

COMPOSITE = load_golden("composite.json")


def test_graph_inputs_match() -> None:
    for name, edges in GOLDEN_GRAPHS.items():
        table = COMPOSITE["input"]["graphs"][name]
        assert [(e.source.value, e.target.value, e.p_low, e.p_high) for e in edges] == [
            (r["from"], r["to"], r["p_low"], r["p_high"]) for r in table
        ]


def test_connectivity_weights_exact() -> None:
    assert len(COMPOSITE["weights"]) == 10
    for case in COMPOSITE["weights"]:
        graph = build_graph(GOLDEN_GRAPHS[case["graph"]])
        counts = {Domain(k): v for k, v in case["active_origin_counts"].items()}
        got = connectivity_weights(graph, counts)
        assert [d.value for d in got] == list(case["weights"])
        assert {d.value: w for d, w in got.items()} == case["weights"]


def test_composite_exact() -> None:
    assert len(COMPOSITE["composite"]) == 2 * 8 * 5
    for case in COMPOSITE["composite"]:
        scores = {Domain(k): (v[0], v[1], v[2]) for k, v in case["domain_scores"].items()}
        weights = {Domain(k): v for k, v in case["weights"].items()}
        got = compute_composite(
            scores,
            weights,
            [Domain(x) for x in case["elevated"]],
            [Domain(x) for x in case["critical"]],
        )
        assert got.low == case["composite_low"], case
        assert got.high == case["composite_high"], case
        assert round(got.margin, 4) == case["compounding_margin"]
        assert round(got.before_low, 4) == case["before_compounding_rounded"]["low"]
        assert round(got.before_high, 4) == case["before_compounding_rounded"]["high"]


def test_active_chain_rule_exact() -> None:
    for case in COMPOSITE["active_chain_rule"]:
        chain = CascadeChain(
            domains=(Domain.CYBER, Domain.OPERATIONAL),
            hop_count=1,
            fire_count=0,
            fire_rate=case["fire_rate"],
            probability_low=case["probability_low"],
            probability_high=1.0,
            blast_radius=(1.0, 1.0),
            onset_window_days=(7.0, 30.0),
            trail=(),
        )
        assert is_active(chain) is case["active"]
