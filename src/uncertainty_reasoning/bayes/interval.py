"""Mean and central interval of a three-state posterior.

The interval is read off the discrete posterior over the state values {0.2, 0.5, 0.8}: the
alpha/2 and 1 - alpha/2 quantiles, followed by three fallback rules that force
low < mean < high. See docs/method.md for the derivation and its consequences.
"""

from __future__ import annotations

import numpy as np

from uncertainty_reasoning.bayes.network import STATE_VALUES, STATES, Posterior

DEFAULT_CONFIDENCE_LEVEL: float = 0.90

# Fallback half-widths used when the quantiles do not straddle the mean.
EDGE_FALLBACK_HALF_WIDTH: float = 0.1
DEGENERATE_FALLBACK_HALF_WIDTH: float = 0.15


def credible_interval(
    posterior: Posterior, confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
) -> tuple[float, float, float]:
    """Return (mean, low, high) for a posterior over (low, medium, high)."""
    scores = np.array([STATE_VALUES[s] for s in STATES], dtype=float)
    probs = np.array(posterior, dtype=float)
    mean = float(np.average(scores, weights=probs))

    alpha = (1.0 - confidence_level) / 2.0
    sorted_idx = np.argsort(scores)
    sorted_scores = scores[sorted_idx]
    sorted_probs = probs[sorted_idx]
    cum = np.cumsum(sorted_probs)

    def weighted_quantile(q: float) -> float:
        idx = int(np.searchsorted(cum, q, side="left"))
        idx = min(idx, len(sorted_scores) - 1)
        return float(sorted_scores[idx])

    low = weighted_quantile(alpha)
    high = weighted_quantile(1.0 - alpha)

    if low >= mean:
        below = sorted_scores[sorted_scores < mean]
        low = float(below[-1]) if len(below) > 0 else max(0.0, mean - EDGE_FALLBACK_HALF_WIDTH)
    if high <= mean:
        above = sorted_scores[sorted_scores > mean]
        high = float(above[0]) if len(above) > 0 else min(1.0, mean + EDGE_FALLBACK_HALF_WIDTH)
    if low >= high:
        low = max(0.0, mean - DEGENERATE_FALLBACK_HALF_WIDTH)
        high = min(1.0, mean + DEGENERATE_FALLBACK_HALF_WIDTH)
    return mean, low, high
