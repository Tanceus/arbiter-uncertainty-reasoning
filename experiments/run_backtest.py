"""E1-E4 and E10: backtest at the headline seed on both graphs.

Writes results/model.json (every model constant), results/backtest.json (E1, per prediction),
results/headline.json (E2-E4) and results/graph_comparison.json (E10).
"""

from __future__ import annotations

from typing import Any

import common
import config as C
from uncertainty_reasoning.bayes import STATE_VALUES, STATES, TOPOLOGIES, build_networks
from uncertainty_reasoning.bayes import network as bn
from uncertainty_reasoning.bayes.interval import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEGENERATE_FALLBACK_HALF_WIDTH,
    EDGE_FALLBACK_HALF_WIDTH,
)
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph import GRAPHS
from uncertainty_reasoning.propagation import state as ps
from uncertainty_reasoning.simulation import montecarlo as mc
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS

COMMAND = "uv run python experiments/run_backtest.py"


def model_constants() -> dict[str, Any]:
    th = DEFAULT_THRESHOLDS
    return {
        "command": COMMAND,
        "domains": [d.value for d in Domain],
        "states": list(STATES),
        "state_values": dict(STATE_VALUES),
        "confidence_level": DEFAULT_CONFIDENCE_LEVEL,
        "interval_fallback_half_widths": {
            "edge": EDGE_FALLBACK_HALF_WIDTH,
            "degenerate": DEGENERATE_FALLBACK_HALF_WIDTH,
        },
        "topologies": {
            d.value: {
                "factors": list(t.factors),
                "intermediate": t.intermediate,
                "risk_node": t.risk_node,
            }
            for d, t in TOPOLOGIES.items()
        },
        "factor_prior": "uniform over the three states",
        "combine_cpd": {
            "mean_factor_index_cutoffs": [bn.COMBINE_LOW_CUTOFF, bn.COMBINE_HIGH_CUTOFF],
            "column_low": list(bn.COMBINE_COLUMN_LOW),
            "column_medium": list(bn.COMBINE_COLUMN_MEDIUM),
            "column_high": list(bn.COMBINE_COLUMN_HIGH),
        },
        "intermediate_to_risk_cpd_rows": [list(r) for r in bn.INTERMEDIATE_TO_RISK],
        "graphs": {
            name: [
                {"from": e.source.value, "to": e.target.value, "p_low": e.p_low, "p_high": e.p_high}
                for e in edges
            ]
            for name, edges in GRAPHS.items()
        },
        "monte_carlo": {
            "n_trials": C.N_TRIALS,
            "max_depth": C.MAX_DEPTH,
            "percentile_base": [mc.PERCENTILE_BASE_LOW, mc.PERCENTILE_BASE_HIGH],
            "percentile_margin": [mc.PERCENTILE_MARGIN_BASE, mc.PERCENTILE_MARGIN_PER_HOP],
            "percentile_clamp": [mc.PERCENTILE_FLOOR, mc.PERCENTILE_CEILING],
            "min_width": {
                "base": mc.MIN_WIDTH_BASE,
                "scale": mc.MIN_WIDTH_SCALE,
                "exponent": mc.MIN_WIDTH_EXPONENT,
            },
            "missing_domain_score": list(mc.MISSING_DOMAIN_SCORE),
        },
        "connectivity_weights": {
            "base": ps.WEIGHT_BASE,
            "per_out_edge": ps.WEIGHT_PER_OUT_EDGE,
            "per_in_edge": ps.WEIGHT_PER_IN_EDGE,
            "per_active_cascade": ps.WEIGHT_PER_ACTIVE_CASCADE,
        },
        "thresholds": {
            "domain_elevated": th.domain_elevated,
            "domain_critical": th.domain_critical,
            "active_probability_low": th.active_probability_low,
            "active_fire_rate": th.active_fire_rate,
            "materialized_severity": th.materialized_severity,
            "composite_min_band_width": th.composite_min_band_width,
            "composite_margin_per_domain": th.composite_margin_per_domain,
        },
    }


def main() -> None:
    out = common.out_dir(__doc__ or "")
    networks = build_networks()
    runs = {name: common.backtest(name, networks) for name in (C.HEADLINE_GRAPH, C.POST_HOC_GRAPH)}

    common.write_json(out, "model.json", model_constants())

    headline = runs[C.HEADLINE_GRAPH]
    common.write_json(
        out,
        "backtest.json",
        {
            "experiment": "E1 backtest, headline seed, headline graph",
            "command": COMMAND,
            "config": common.config_snapshot(),
            "graph": C.HEADLINE_GRAPH,
            "scenarios": [
                {
                    "event": r.scenario_id,
                    "elevated_domains": [d.value for d in r.state.elevated],
                    "n_active_cascades": len(r.state.active),
                    "n_dormant_cascades": len(r.state.dormant),
                    "composite_weights": {d.value: w for d, w in r.state.weights.items()},
                    "overall_flagged": r.overall_flagged,
                    "misses": [
                        {"kind": m.kind, "path": list(m.path), "reason": m.reason} for m in r.misses
                    ],
                }
                for r in headline
            ],
            "predictions": [common.prediction_row(p) for p in common.predictions_of(headline)],
        },
    )

    common.write_json(
        out,
        "headline.json",
        {
            "experiment": "E2 interval coverage, E3 flag recall, E4 mean squared error",
            "command": COMMAND,
            "config": common.config_snapshot(),
            "graph": C.HEADLINE_GRAPH,
            **common.summarize(common.predictions_of(headline), bootstrap=True),
        },
    )

    common.write_json(
        out,
        "graph_comparison.json",
        {
            "experiment": "E10 headline graph vs graph revised after observing outcomes",
            "command": COMMAND,
            "config": common.config_snapshot(),
            "rows": [
                {
                    "graph": name,
                    "n_edges": len(GRAPHS[name]),
                    "label": (
                        "headline"
                        if name == C.HEADLINE_GRAPH
                        else "post-hoc: changed after observing outcomes"
                    ),
                    **common.summarize(common.predictions_of(res), bootstrap=False),
                }
                for name, res in runs.items()
            ],
        },
    )


if __name__ == "__main__":
    main()
