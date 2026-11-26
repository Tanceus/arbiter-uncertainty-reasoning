"""E7: coverage and flag recall over one-dimensional threshold grids (headline seed).

Writes results/sensitivity.json. Reports full curves; no value is selected.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import common
import config as C
from uncertainty_reasoning.bayes import build_networks
from uncertainty_reasoning.calibration import (
    flag_recall,
    interval_coverage,
    mean_squared_error,
    wilson_interval,
)
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS

COMMAND = "uv run python experiments/sensitivity.py"

GRIDS: dict[str, tuple[float, ...]] = {
    "active_probability_low": C.ACTIVE_PROBABILITY_LOW_GRID,
    "active_fire_rate": C.ACTIVE_FIRE_RATE_GRID,
    "domain_elevated": C.DOMAIN_ELEVATED_GRID,
}


def main() -> None:
    out = common.out_dir(__doc__ or "")
    networks = build_networks()
    curves: dict[str, Any] = {}
    for field, grid in GRIDS.items():
        chosen = getattr(DEFAULT_THRESHOLDS, field)
        points = []
        for value in grid:
            th = replace(DEFAULT_THRESHOLDS, **{field: value})
            preds = common.predictions_of(
                common.backtest(C.HEADLINE_GRAPH, networks, thresholds=th)
            )
            cov = interval_coverage(preds)
            rec = flag_recall(preds, th.materialized_severity)
            points.append(
                {
                    "value": value,
                    "author_chosen": value == chosen,
                    "coverage_k": cov.k,
                    "flag_recall_k": rec.k,
                    "n": cov.n,
                    "coverage_rate": cov.rate,
                    "coverage_wilson_95": list(wilson_interval(cov.k, cov.n, C.CI_LEVEL)),
                    "flag_recall_rate": rec.rate,
                    "flag_recall_wilson_95": list(wilson_interval(rec.k, rec.n, C.CI_LEVEL)),
                    "mean_squared_error": mean_squared_error(preds),
                }
            )
        curves[field] = {"author_chosen_value": chosen, "points": points}
    common.write_json(
        out,
        "sensitivity.json",
        {
            "experiment": "E7 threshold sensitivity (one threshold varied at a time)",
            "command": COMMAND,
            "config": common.config_snapshot(),
            "graph": C.HEADLINE_GRAPH,
            "note": "Full curves; no value is selected or recommended.",
            "curves": curves,
        },
    )


if __name__ == "__main__":
    main()
