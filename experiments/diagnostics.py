"""E8 support diagnostic and E9 specificity status.

Writes results/support_diagnostic.json and results/specificity.json.
"""

from __future__ import annotations

import common
import config as C
from uncertainty_reasoning.backtest import Prediction
from uncertainty_reasoning.bayes import build_networks
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS

COMMAND = "uv run python experiments/diagnostics.py"


def outside_support(p: Prediction) -> bool:
    low, high = p.support
    return p.observed < low or p.observed > high


def main() -> None:
    out = common.out_dir(__doc__ or "")
    preds = common.predictions_of(common.backtest(C.HEADLINE_GRAPH, build_networks()))
    failures = [p for p in preds if not common.contains(p)]
    outside = [p for p in failures if outside_support(p)]
    rows = [
        {
            "event": p.scenario_id,
            "kind": p.kind,
            "path": list(p.path),
            "observed": p.observed,
            "interval": [p.predicted_low, p.predicted_high],
            "support": list(p.support),
            "matched": p.matched,
            "outside_support": outside_support(p),
            "side": "above" if p.observed > p.predicted_high else "below",
        }
        for p in failures
    ]
    by_kind = {
        kind: {
            "failures": sum(1 for p in failures if p.kind == kind),
            "outside_support": sum(1 for p in outside if p.kind == kind),
        }
        for kind in common.KINDS
    }
    common.write_json(
        out,
        "support_diagnostic.json",
        {
            "experiment": "E8 support diagnostic for every interval that misses its observation",
            "command": COMMAND,
            "config": common.config_snapshot(),
            "graph": C.HEADLINE_GRAPH,
            "n_predictions": len(preds),
            "n_failures": len(failures),
            "n_outside_support": len(outside),
            "fraction_outside_support": len(outside) / len(failures) if failures else None,
            "n_failures_above_interval": sum(1 for r in rows if r["side"] == "above"),
            "by_kind": by_kind,
            "failures": rows,
        },
    )

    n_negative = sum(1 for p in preds if p.observed < DEFAULT_THRESHOLDS.materialized_severity)
    common.write_json(
        out,
        "specificity.json",
        {
            "experiment": "E9 specificity / false-positive rate",
            "command": COMMAND,
            "status": "PENDING",
            "reason": (
                "Specificity needs encoded negatives (outcomes judged not to materialize). "
                "Every encoded outcome is at or above the materialization threshold, and no "
                "negative-control events are encoded."
            ),
            "n_predictions": len(preds),
            "n_encoded_negatives": n_negative,
            "materialized_threshold": DEFAULT_THRESHOLDS.materialized_severity,
        },
    )


if __name__ == "__main__":
    main()
