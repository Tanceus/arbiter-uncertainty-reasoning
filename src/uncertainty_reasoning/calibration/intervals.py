"""Confidence intervals for proportions and a cluster (by-event) bootstrap."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence

import numpy as np
from scipy import stats


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (Wilson 1927)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a binomial proportion."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


def cluster_bootstrap[T](
    items: Sequence[T],
    cluster_of: Callable[[T], Hashable],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_reps: int,
    rng: np.random.Generator,
    confidence: float = 0.95,
) -> tuple[float, float, list[float]]:
    """Percentile bootstrap that resamples whole clusters (events) with replacement.

    Returns (low, high, replicate values). A replicate whose statistic is undefined (the
    statistic raises ValueError, e.g. an empty denominator) is skipped, so the number of
    usable replicates is len(replicate values), which callers report.
    """
    clusters: dict[Hashable, list[T]] = {}
    for item in items:
        clusters.setdefault(cluster_of(item), []).append(item)
    keys = list(clusters)
    replicates: list[float] = []
    for _ in range(n_reps):
        picks = rng.integers(0, len(keys), size=len(keys))
        sample = [item for i in picks for item in clusters[keys[int(i)]]]
        try:
            replicates.append(statistic(sample))
        except ValueError:
            continue
    alpha = 1.0 - confidence
    low = float(np.percentile(replicates, 100.0 * alpha / 2.0))
    high = float(np.percentile(replicates, 100.0 * (1.0 - alpha / 2.0)))
    return low, high, replicates
