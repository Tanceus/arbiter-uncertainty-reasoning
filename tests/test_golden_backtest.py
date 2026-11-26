"""The full backtest equals the goldens for both graphs."""

from __future__ import annotations

import json

import pytest

from tests.conftest import GOLDEN_GRAPHS, MC_TOL, SCENARIO_DIR, load_golden
from uncertainty_reasoning.backtest import (
    CASCADE,
    DOMAIN,
    all_predictions,
    load_scenarios,
    run_backtest,
)
from uncertainty_reasoning.bayes import DomainNetwork
from uncertainty_reasoning.calibration import flag_recall, interval_coverage, mean_squared_error
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph import build_graph
from uncertainty_reasoning.thresholds import MATERIALIZED_SEVERITY_THRESHOLD

BACKTEST = load_golden("backtest.json")
SCENARIOS = load_scenarios(SCENARIO_DIR)


def test_scenario_files_match_golden_input() -> None:
    gold = BACKTEST["input"]["scenarios"]
    assert [s.id for s in SCENARIOS] == [g["id"] for g in gold]
    by_id = {g["id"]: g for g in gold}
    for s in SCENARIOS:
        g = by_id[s.id]
        assert s.event_date == g["event_date"]
        assert {d.value: dict(ev) for d, ev in s.evidence.items()} == g["evidence"]
        assert {d.value: v for d, v in s.domain_outcomes} == g["outcome_domains"]
        assert [[[d.value for d in c.path], c.severity] for c in s.cascade_outcomes] == g[
            "outcome_cascades"
        ]
        assert s.composite_severity == g["outcome_composite"]
        # Key order inside the file is preserved (it fixes prediction order).
        raw = json.loads((SCENARIO_DIR / f"{s.id}.json").read_text(encoding="utf-8"))
        assert list(raw["outcome"]["domains"]) == list(g["outcome_domains"])


@pytest.mark.parametrize("graph_name", list(GOLDEN_GRAPHS))
def test_backtest_matches_golden(graph_name: str, networks: dict[Domain, DomainNetwork]) -> None:
    gold = next(r for r in BACKTEST["runs"] if r["graph"] == graph_name)
    inp = BACKTEST["input"]
    results = run_backtest(
        SCENARIOS,
        build_graph(GOLDEN_GRAPHS[graph_name]),
        networks,
        seed=inp["rng_seed"],
        n_trials=inp["n_trials"],
        max_depth=inp["max_depth"],
    )
    preds = all_predictions(results)
    assert len(preds) == len(gold["predictions"]) == 23
    for p, g in zip(preds, gold["predictions"], strict=True):
        assert p.scenario_id == g["scenario_id"]
        assert p.kind == g["kind"]
        assert list(p.path) == g["path"]
        assert p.observed == g["actual_outcome"]
        assert p.flagged == g["flagged"]
        if p.kind == DOMAIN:
            assert (p.predicted_mean, p.predicted_low, p.predicted_high) == (
                g["predicted_mean"],
                g["predicted_low"],
                g["predicted_high"],
            )
        else:
            assert p.predicted_mean == pytest.approx(g["predicted_mean"], abs=MC_TOL, rel=0)
            assert p.predicted_low == pytest.approx(g["predicted_low"], abs=MC_TOL, rel=0)
            assert p.predicted_high == pytest.approx(g["predicted_high"], abs=MC_TOL, rel=0)

    for r, g in zip(results, gold["scenarios"], strict=True):
        assert r.scenario_id == g["scenario_id"]
        assert r.overall_flagged == g["overall_flagged"]
        assert len(r.misses) == g["n_misses"]
        comp = g["composite"]
        assert r.state.composite.low == pytest.approx(comp["low"], abs=MC_TOL, rel=0)
        assert r.state.composite.high == pytest.approx(comp["high"], abs=MC_TOL, rel=0)
        assert r.state.composite.mean == pytest.approx(comp["mean"], abs=MC_TOL, rel=0)
        cascades = [p for p in r.predictions if p.kind == CASCADE]
        for p, cc in zip(cascades, g["cascade_comparisons"], strict=True):
            assert p.matched == (cc["status"] is not None)

    s = gold["summary"]
    assert mean_squared_error(preds) == pytest.approx(s["mse"], abs=MC_TOL, rel=0)
    rec = flag_recall(preds, MATERIALIZED_SEVERITY_THRESHOLD)
    cov = interval_coverage(preds)
    assert (rec.k, rec.n) == (s["flagged_hits"], s["flagged_total"])
    assert (cov.k, cov.n) == (s["covered"], s["coverage_total"])
    assert len(preds) == s["n_predictions"]
