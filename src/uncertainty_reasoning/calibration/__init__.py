"""Evaluation metrics, proportion intervals and the by-event bootstrap."""

from uncertainty_reasoning.calibration.intervals import (
    clopper_pearson_interval,
    cluster_bootstrap,
    wilson_interval,
)
from uncertainty_reasoning.calibration.metrics import (
    Proportion,
    Scored,
    flag_recall,
    interval_coverage,
    mean_squared_error,
)

__all__ = [
    "Proportion",
    "Scored",
    "clopper_pearson_interval",
    "cluster_bootstrap",
    "flag_recall",
    "interval_coverage",
    "mean_squared_error",
    "wilson_interval",
]
