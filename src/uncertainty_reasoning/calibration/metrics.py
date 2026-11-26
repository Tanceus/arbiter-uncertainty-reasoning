"""Evaluation metrics on scored predictions. Definitions: docs/evaluation.md."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class Scored(Protocol):
    @property
    def predicted_mean(self) -> float: ...
    @property
    def predicted_low(self) -> float: ...
    @property
    def predicted_high(self) -> float: ...
    @property
    def observed(self) -> float: ...
    @property
    def flagged(self) -> bool: ...


@dataclass(frozen=True)
class Proportion:
    k: int
    n: int

    @property
    def rate(self) -> float:
        if self.n == 0:
            raise ValueError("rate of an empty proportion is undefined")
        return self.k / self.n


def mean_squared_error(predictions: Sequence[Scored]) -> float:
    """Mean of (predicted_mean - observed)^2. The target is a continuous severity in [0, 1]."""
    if not predictions:
        raise ValueError("mean squared error of no predictions is undefined")
    return sum((p.predicted_mean - p.observed) ** 2 for p in predictions) / len(predictions)


def interval_coverage(predictions: Sequence[Scored]) -> Proportion:
    """Number of predictions whose closed interval [low, high] contains the observed value."""
    k = sum(1 for p in predictions if p.predicted_low <= p.observed <= p.predicted_high)
    return Proportion(k, len(predictions))


def flag_recall(predictions: Sequence[Scored], materialized_threshold: float) -> Proportion:
    """Among predictions whose observed value is >= the threshold, the number flagged."""
    positives = [p for p in predictions if p.observed >= materialized_threshold]
    return Proportion(sum(1 for p in positives if p.flagged), len(positives))
