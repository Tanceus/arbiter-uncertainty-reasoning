"""E6: rerun the headline backtest for every seed in SWEEP_SEEDS. Writes results/seed_sweep.json."""

from __future__ import annotations

import statistics
from typing import Any

import common
import config as C
from uncertainty_reasoning.bayes import build_networks
from uncertainty_reasoning.calibration import flag_recall, interval_coverage, mean_squared_error
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS

COMMAND = "uv run python experiments/seed_sweep.py"


def describe(values: list[float], headline: float) -> dict[str, Any]:
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
        "headline_seed_value": headline,
    }


def main() -> None:
    out = common.out_dir(__doc__ or "")
    networks = build_networks()
    per_seed: list[dict[str, Any]] = []
    for seed in C.SWEEP_SEEDS:
        preds = common.predictions_of(common.backtest(C.HEADLINE_GRAPH, networks, seed=seed))
        cov = interval_coverage(preds)
        rec = flag_recall(preds, DEFAULT_THRESHOLDS.materialized_severity)
        per_seed.append(
            {
                "seed": seed,
                "coverage_k": cov.k,
                "flag_recall_k": rec.k,
                "n": cov.n,
                "mean_squared_error": mean_squared_error(preds),
            }
        )
    head = next(r for r in per_seed if r["seed"] == C.SEED)
    summary = {
        metric: describe([float(r[metric]) for r in per_seed], float(head[metric]))
        for metric in ("coverage_k", "flag_recall_k", "mean_squared_error")
    }
    common.write_json(
        out,
        "seed_sweep.json",
        {
            "experiment": "E6 seed sweep",
            "command": COMMAND,
            "config": {**common.config_snapshot(), "seeds": list(C.SWEEP_SEEDS)},
            "graph": C.HEADLINE_GRAPH,
            "n_seeds": len(per_seed),
            "summary": summary,
            "per_seed": per_seed,
        },
    )


if __name__ == "__main__":
    main()
