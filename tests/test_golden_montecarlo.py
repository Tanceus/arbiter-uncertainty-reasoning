"""Seeded Monte Carlo output equals the goldens (counts exactly, floats within 1e-12)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.conftest import GOLDEN_GRAPHS, MC_TOL, load_golden
from uncertainty_reasoning.bayes import DomainNetwork, assess_domain
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph import build_graph
from uncertainty_reasoning.propagation import Cascade, compute_state
from uncertainty_reasoning.simulation import (
    CascadeChain,
    CascadeStep,
    DomainScore,
    blast_radius,
    onset_window,
    percentile_bounds,
    simulate_cascade,
)

HELPERS = load_golden("montecarlo_helpers.json")
CASCADES = load_golden("cascade_seeded.json")
STATES = load_golden("risk_state_seeded.json")


def test_percentile_bounds_exact() -> None:
    arrays = HELPERS["input"]["arrays"]
    for case in HELPERS["percentile_bounds"]:
        got = percentile_bounds(np.array(arrays[case["array"]]), case["hop_count"])
        assert got == (case["low"], case["high"]), case


def test_hop_windows_exact() -> None:
    for case in HELPERS["hop_windows"]:
        assert list(onset_window(case["hop_count"])) == case["onset"]
        assert list(blast_radius(case["hop_count"])) == case["blast_radius"]


def test_edge_order_as_loaded_matches_insertion_order() -> None:
    for name, order in CASCADES["input"]["edge_order_as_loaded"].items():
        assert [[e.source.value, e.target.value] for e in GOLDEN_GRAPHS[name]] == order


def state_scores(networks: dict[Domain, DomainNetwork]) -> dict[Domain, DomainScore]:
    evidence = CASCADES["input"]["domain_evidence"]
    out: dict[Domain, DomainScore] = {}
    for d in Domain:
        a = assess_domain(networks[d], evidence.get(d.value))
        out[d] = (a.mean, a.low, a.high)
    return out


def check_trail(steps: tuple[CascadeStep, ...], golden: list[dict[str, Any]]) -> None:
    assert len(steps) == len(golden)
    for s, g in zip(steps, golden, strict=True):
        assert (s.source.value, s.target.value) == (g["from"], g["to"])
        assert s.sampled_probability == pytest.approx(g["sampled_probability"], abs=MC_TOL, rel=0)
        assert (s.p_low, s.p_high) == (
            g["propagation_strength"]["low"],
            g["propagation_strength"]["high"],
        )


def check_common(c: CascadeChain | Cascade, g: dict[str, Any]) -> None:
    assert [d.value for d in c.domains] == g["domains"]
    assert c.hop_count == g["hop_count"]
    assert c.fire_rate == g["fire_rate"]
    assert c.probability_low == pytest.approx(g["combined_probability_low"], abs=MC_TOL, rel=0)
    assert c.probability_high == pytest.approx(g["combined_probability_high"], abs=MC_TOL, rel=0)
    assert list(c.blast_radius) == g["blast_radius"]
    assert list(c.onset_window_days) == g["onset_window_days"]
    check_trail(c.trail, g["trail"])


def test_simulate_cascade_seeded(networks: dict[Domain, DomainNetwork]) -> None:
    scores = state_scores(networks)
    sims = CASCADES["simulations"]
    assert len(sims) == 2 * 2 * 6
    for sim in sims:
        graph = build_graph(GOLDEN_GRAPHS[sim["graph"]])
        chains = simulate_cascade(
            graph,
            scores,
            Domain(sim["origin"]),
            max_depth=sim["max_depth"],
            n_trials=sim["n_trials"],
            rng=np.random.default_rng(sim["seed"]),
        )
        assert len(chains) == len(sim["chains"]), (sim["graph"], sim["seed"], sim["origin"])
        for c, g in zip(chains, sim["chains"], strict=True):
            assert c.fire_count == g["fire_count"]
            check_common(c, g)


def test_cross_domain_state_seeded(networks: dict[Domain, DomainNetwork]) -> None:
    scores = state_scores(networks)
    assert len(STATES["states"]) == 4
    for st in STATES["states"]:
        graph = build_graph(GOLDEN_GRAPHS[st["graph"]])
        got = compute_state(
            graph,
            scores,
            rng=np.random.default_rng(st["seed"]),
            n_trials=st["n_trials"],
            max_depth=st["max_depth"],
        )
        assert {d.value: list(v) for d, v in got.domain_scores.items()} == st["domain_scores"]
        assert [d.value for d in got.elevated] == st["elevated_domains"]
        assert [d.value for d in got.critical] == st["critical_domains"]
        assert got.composite.low == pytest.approx(st["composite_low"], abs=MC_TOL, rel=0)
        assert got.composite.high == pytest.approx(st["composite_high"], abs=MC_TOL, rel=0)
        assert round(got.composite.margin, 4) == st["compounding_margin"]
        assert {d.value: round(w, 4) for d, w in got.weights.items()} == st[
            "domain_weights_rounded"
        ]
        assert list(got.total_exposure) == st["total_exposure"]
        pairs = ((got.active, st["active_cascades"]), (got.dormant, st["dormant_cascades"]))
        for mine, gold in pairs:
            assert len(mine) == len(gold)
            for c, g in zip(mine, gold, strict=True):
                assert c.origin.value == g["origin_domain"]
                assert c.status == g["status"]
                check_common(c, g)
