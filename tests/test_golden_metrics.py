"""Metric functions equal the goldens on fixed vectors."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from tests.conftest import load_golden
from uncertainty_reasoning.calibration import flag_recall, interval_coverage, mean_squared_error

METRICS = load_golden("metrics.json")


@dataclass(frozen=True)
class Row:
    predicted_mean: float
    predicted_low: float
    predicted_high: float
    observed: float
    flagged: bool


ROWS = [
    Row(
        v["predicted_mean"],
        v["predicted_low"],
        v["predicted_high"],
        v["actual_outcome"],
        v["flagged"],
    )
    for v in METRICS["input"]["predictions"]
]
SUBSETS = {"all": ROWS, "first_five": ROWS[:5]}


@pytest.mark.parametrize("name", ["all", "first_five"])
def test_metrics_exact(name: str) -> None:
    rows = SUBSETS[name]
    gold = METRICS["results"][name]
    assert mean_squared_error(rows) == gold["mse"]
    cov = interval_coverage(rows)
    assert [cov.rate, cov.k, cov.n] == gold["containment"]
    for key, threshold in (("flag_rate_at_0.60", 0.60), ("flag_rate_at_0.70", 0.70)):
        rec = flag_recall(rows, threshold)
        assert [rec.rate, rec.k, rec.n] == gold[key]


def test_empty_input_counts_match_and_rates_are_undefined() -> None:
    gold = METRICS["results"]["empty"]
    cov = interval_coverage([])
    rec = flag_recall([], 0.60)
    # The reference returned a rate of 1.0 for empty input; here the rate is undefined.
    assert (cov.k, cov.n) == (gold["containment"][1], gold["containment"][2])
    assert (rec.k, rec.n) == (gold["flag_rate_at_0.60"][1], gold["flag_rate_at_0.60"][2])
    with pytest.raises(ValueError):
        _ = cov.rate
    with pytest.raises(ValueError):
        mean_squared_error([])
