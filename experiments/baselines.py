"""E5: baselines scored on the same 23 targets as the model. Writes results/baselines.json."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import common
import config as C
from uncertainty_reasoning.backtest import Prediction
from uncertainty_reasoning.bayes import build_networks
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS

COMMAND = "uv run python experiments/baselines.py"


def with_point(preds: Sequence[Prediction], points: Sequence[float]) -> list[Prediction]:
    low, high = C.FIXED_BASELINE_INTERVAL
    return [
        replace(
            p,
            predicted_mean=m,
            predicted_low=low,
            predicted_high=high,
            flagged=m >= DEFAULT_THRESHOLDS.domain_elevated,
        )
        for p, m in zip(preds, points, strict=True)
    ]


def leave_one_event_out_means(preds: Sequence[Prediction]) -> list[float]:
    out = []
    for p in preds:
        others = [q.observed for q in preds if q.scenario_id != p.scenario_id]
        out.append(sum(others) / len(others))
    return out


def main() -> None:
    out = common.out_dir(__doc__ or "")
    model = common.predictions_of(common.backtest(C.HEADLINE_GRAPH, build_networks()))
    rows: list[dict[str, Any]] = [
        {
            "name": "model",
            "point_prediction": "model",
            "interval": "model",
            **common.summarize(model, bootstrap=False),
        },
        {
            "name": "constant 0.5",
            "point_prediction": C.CONSTANT_PREDICTION,
            "interval": list(C.FIXED_BASELINE_INTERVAL),
            **common.summarize(
                with_point(model, [C.CONSTANT_PREDICTION] * len(model)), bootstrap=False
            ),
        },
        {
            "name": "base rate (leave-one-event-out mean severity)",
            "point_prediction": "mean observed severity of the other four events",
            "interval": list(C.FIXED_BASELINE_INTERVAL),
            "points": leave_one_event_out_means(model),
            **common.summarize(
                with_point(model, leave_one_event_out_means(model)), bootstrap=False
            ),
        },
    ]
    common.write_json(
        out,
        "baselines.json",
        {
            "experiment": "E5 baselines on identical targets",
            "command": COMMAND,
            "config": {
                **common.config_snapshot(),
                "constant_prediction": C.CONSTANT_PREDICTION,
                "fixed_interval": list(C.FIXED_BASELINE_INTERVAL),
            },
            "note": (
                "Both baselines use the fixed interval for coverage, so their coverage rows are "
                "identical. Every target is a positive, so any rule that flags everything has "
                "flag recall n/n."
            ),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
