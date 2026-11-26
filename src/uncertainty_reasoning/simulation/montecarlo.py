"""Monte Carlo cascade simulation over the causal graph.

For every simple path from an origin domain (up to ``max_depth`` hops) and every trial:

    combined = U(origin_low, origin_high)
    for each hop (u -> v):
        p    = U(p_low(u, v), p_high(u, v))
        f    = U(low(v), high(v))
        combined *= p * f
        the hop "fires" with probability p; the chain stops at the first hop that does not fire

``combined`` (clipped to [0, 1]) is recorded for every trial; the chain "fired" in a trial if
every hop fired. The chain interval is a pair of percentiles of the recorded values, widened to
a minimum width that grows with the number of hops. See docs/method.md.

All randomness comes from the ``numpy.random.Generator`` passed in by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np

from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph.causal_graph import enumerate_paths

# (mean, low, high) for a domain.
DomainScore = tuple[float, float, float]

# Score used for a domain that has no entry in the score map.
MISSING_DOMAIN_SCORE: DomainScore = (0.5, 0.2, 0.8)

# Percentile margin: 2 + 2 * (hops - 1), applied to the 5th / 95th percentiles.
PERCENTILE_BASE_LOW: float = 5.0
PERCENTILE_BASE_HIGH: float = 95.0
PERCENTILE_MARGIN_BASE: float = 2.0
PERCENTILE_MARGIN_PER_HOP: float = 2.0
PERCENTILE_FLOOR: float = 0.5
PERCENTILE_CEILING: float = 99.5

# Minimum interval width: 0.06 + 0.10 * hops ** 1.2.
MIN_WIDTH_BASE: float = 0.06
MIN_WIDTH_SCALE: float = 0.10
MIN_WIDTH_EXPONENT: float = 1.2

# Descriptive ranges reported with each chain (not evaluated in the backtest).
ONSET_DAYS_LOW_PER_HOP: float = 7.0
ONSET_DAYS_HIGH_PER_HOP: float = 30.0
ONSET_INFLATION_PER_EXTRA_HOP: float = 0.25
BLAST_RADIUS_EXTRA_PER_HOP: float = 0.5


@dataclass(frozen=True)
class CascadeStep:
    source: Domain
    target: Domain
    sampled_probability: float
    p_low: float
    p_high: float


@dataclass(frozen=True)
class CascadeChain:
    domains: tuple[Domain, ...]
    hop_count: int
    fire_count: int
    fire_rate: float
    probability_low: float
    probability_high: float
    blast_radius: tuple[float, float]
    onset_window_days: tuple[float, float]
    trail: tuple[CascadeStep, ...]


def percentile_bounds(samples: np.ndarray, hop_count: int) -> tuple[float, float]:
    """Interval for a chain from its Monte Carlo samples (see module docstring)."""
    if len(samples) == 0:
        return 0.0, 0.0
    margin = PERCENTILE_MARGIN_BASE + (hop_count - 1) * PERCENTILE_MARGIN_PER_HOP
    lower_pct = max(PERCENTILE_FLOOR, PERCENTILE_BASE_LOW - margin)
    upper_pct = min(PERCENTILE_CEILING, PERCENTILE_BASE_HIGH + margin)
    low = float(np.percentile(samples, lower_pct))
    high = float(np.percentile(samples, upper_pct))

    min_width = MIN_WIDTH_BASE + MIN_WIDTH_SCALE * (hop_count**MIN_WIDTH_EXPONENT)
    if high - low < min_width:
        high = min(1.0, max(high, low + min_width))
        low = max(0.0, high - min_width)
    if low >= high:
        high = min(1.0, low + min_width)
    return low, high


def onset_window(hop_count: int) -> tuple[float, float]:
    inflation = 1.0 + ONSET_INFLATION_PER_EXTRA_HOP * (hop_count - 1)
    return ONSET_DAYS_LOW_PER_HOP * hop_count, ONSET_DAYS_HIGH_PER_HOP * hop_count * inflation


def blast_radius(hop_count: int) -> tuple[float, float]:
    return float(hop_count), float(hop_count) + BLAST_RADIUS_EXTRA_PER_HOP * (hop_count - 1)


def simulate_cascade(
    graph: nx.DiGraph,
    domain_scores: Mapping[Domain, DomainScore],
    origin: Domain,
    *,
    max_depth: int,
    n_trials: int,
    rng: np.random.Generator,
) -> list[CascadeChain]:
    """Simulate every chain from ``origin``; chains sorted by (fire rate, hops), descending."""
    catalog = enumerate_paths(graph, origin, max_depth)
    samples: dict[tuple[Domain, ...], list[float]] = {}
    trails: dict[tuple[Domain, ...], list[CascadeStep]] = {}
    fires: dict[tuple[Domain, ...], int] = {}

    _, start_low, start_high = domain_scores.get(origin, MISSING_DOMAIN_SCORE)

    for _ in range(n_trials):
        for nodes, hops in catalog:
            combined = rng.uniform(start_low, start_high)
            trail: list[CascadeStep] = []
            fired = True
            for u, v in hops:
                attrs = graph.edges[u, v]
                p_low: float = attrs["p_low"]
                p_high: float = attrs["p_high"]
                step_prob = rng.uniform(p_low, p_high)
                _, target_low, target_high = domain_scores.get(v, MISSING_DOMAIN_SCORE)
                domain_factor = rng.uniform(target_low, target_high)
                combined *= step_prob * domain_factor
                trail.append(CascadeStep(u, v, float(step_prob), p_low, p_high))
                if rng.random() > step_prob:
                    fired = False
                    break
            samples.setdefault(nodes, []).append(float(np.clip(combined, 0.0, 1.0)))
            if fired:
                fires[nodes] = fires.get(nodes, 0) + 1
                if nodes not in trails:
                    trails[nodes] = trail

    chains: list[CascadeChain] = []
    for nodes, values in samples.items():
        hop_count = len(nodes) - 1
        low, high = percentile_bounds(np.array(values), hop_count)
        n_fired = fires.get(nodes, 0)
        chains.append(
            CascadeChain(
                domains=nodes,
                hop_count=hop_count,
                fire_count=n_fired,
                fire_rate=n_fired / n_trials,
                probability_low=low,
                probability_high=high,
                blast_radius=blast_radius(hop_count),
                onset_window_days=onset_window(hop_count),
                trail=tuple(trails.get(nodes, [])),
            )
        )
    chains.sort(key=lambda c: (-c.fire_rate, -c.hop_count))
    return chains


def chain_support(
    graph: nx.DiGraph,
    domain_scores: Mapping[Domain, DomainScore],
    nodes: Sequence[Domain],
) -> tuple[float, float]:
    """Smallest and largest value a Monte Carlo sample of ``combined`` can take for this chain.

    Every factor is drawn from a bounded uniform on [0, 1]. A trial that stops at hop k keeps
    the running multiplication up to and including hop k. The smallest possible sample
    multiplies every lower end over all hops; the largest is the maximum, over k, of the upper
    ends multiplied over the first k hops.
    """
    _, low, high = domain_scores.get(nodes[0], MISSING_DOMAIN_SCORE)
    prefix_highs: list[float] = []
    for u, v in zip(nodes[:-1], nodes[1:], strict=True):
        attrs = graph.edges[u, v]
        _, t_low, t_high = domain_scores.get(v, MISSING_DOMAIN_SCORE)
        low *= attrs["p_low"] * t_low
        high *= attrs["p_high"] * t_high
        prefix_highs.append(high)
    return max(0.0, low), min(1.0, max(prefix_highs))
