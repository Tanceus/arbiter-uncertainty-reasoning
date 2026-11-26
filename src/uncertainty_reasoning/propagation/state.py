"""Cross-domain state: cascades from every elevated domain plus a connectivity-weighted composite.

1. Elevated domains (mean >= domain_elevated) seed cascade simulations, in domain order, all
   drawing from one shared random generator.
2. Each simulated chain with at least one hop is "active" if its lower probability bound or its
   fire rate reaches the active thresholds, else "dormant". When two origins produce the same
   path, the version with the higher fire rate is kept.
3. Domain weights come from the graph: raw(d) = 1 + 0.5 out(d) + 0.25 in(d) + 0.3 a(d), where
   a(d) counts active cascades originating in d; weights are raw / sum(raw).
4. The composite interval is the weighted sum of domain lows and highs, widened by a
   compounding margin. See docs/method.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np

from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.simulation.montecarlo import (
    CascadeChain,
    CascadeStep,
    DomainScore,
    simulate_cascade,
)
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS, Thresholds

WEIGHT_BASE: float = 1.0
WEIGHT_PER_OUT_EDGE: float = 0.5
WEIGHT_PER_IN_EDGE: float = 0.25
WEIGHT_PER_ACTIVE_CASCADE: float = 0.3

ACTIVE = "active"
DORMANT = "dormant"


@dataclass(frozen=True)
class Cascade:
    domains: tuple[Domain, ...]
    origin: Domain
    status: str
    hop_count: int
    fire_rate: float
    probability_low: float
    probability_high: float
    blast_radius: tuple[float, float]
    onset_window_days: tuple[float, float]
    trail: tuple[CascadeStep, ...]


@dataclass(frozen=True)
class Composite:
    low: float
    high: float
    before_low: float
    before_high: float
    margin: float

    @property
    def mean(self) -> float:
        """Midpoint of the composite interval (used as its point prediction)."""
        return (self.low + self.high) / 2.0


@dataclass(frozen=True)
class CrossDomainState:
    domain_scores: Mapping[Domain, DomainScore]
    elevated: tuple[Domain, ...]
    critical: tuple[Domain, ...]
    active: tuple[Cascade, ...]
    dormant: tuple[Cascade, ...]
    weights: Mapping[Domain, float]
    composite: Composite
    total_exposure: tuple[float, float]


def connectivity_weights(
    graph: nx.DiGraph, active_origin_counts: Mapping[Domain, int]
) -> dict[Domain, float]:
    raw: dict[Domain, float] = {}
    for d in Domain:
        raw[d] = (
            WEIGHT_BASE
            + WEIGHT_PER_OUT_EDGE * graph.out_degree(d)
            + WEIGHT_PER_IN_EDGE * graph.in_degree(d)
            + WEIGHT_PER_ACTIVE_CASCADE * active_origin_counts.get(d, 0)
        )
    total = sum(raw.values()) or 1.0
    return {d: v / total for d, v in raw.items()}


def compute_composite(
    domain_scores: Mapping[Domain, DomainScore],
    weights: Mapping[Domain, float],
    elevated: Sequence[Domain],
    critical: Sequence[Domain],
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> Composite:
    comp_low = sum(weights[d] * domain_scores[d][1] for d in weights)
    comp_high = sum(weights[d] * domain_scores[d][2] for d in weights)
    before_low, before_high = comp_low, comp_high

    margin = thresholds.composite_margin_per_domain * max(0, len(elevated) - 1)
    if len(critical) >= 2:
        margin += thresholds.composite_margin_per_domain

    width = comp_high - comp_low
    target_width = max(width + margin, thresholds.composite_min_band_width)
    if target_width > width:
        expansion = (target_width - width) / 2.0
        comp_low = max(0.0, comp_low - expansion)
        comp_high = min(1.0, comp_high + expansion)
    if comp_low >= comp_high:
        comp_high = min(1.0, comp_low + thresholds.composite_min_band_width)
    return Composite(comp_low, comp_high, before_low, before_high, margin)


def is_active(chain: CascadeChain, thresholds: Thresholds = DEFAULT_THRESHOLDS) -> bool:
    return (
        chain.probability_low >= thresholds.active_probability_low
        or chain.fire_rate >= thresholds.active_fire_rate
    )


def compute_state(
    graph: nx.DiGraph,
    domain_scores: Mapping[Domain, DomainScore],
    *,
    rng: np.random.Generator,
    n_trials: int,
    max_depth: int,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CrossDomainState:
    elevated = tuple(d for d in Domain if domain_scores[d][0] >= thresholds.domain_elevated)
    critical = tuple(d for d in Domain if domain_scores[d][0] >= thresholds.domain_critical)

    by_path: dict[tuple[Domain, ...], Cascade] = {}
    for origin in elevated:
        chains = simulate_cascade(
            graph, domain_scores, origin, max_depth=max_depth, n_trials=n_trials, rng=rng
        )
        for chain in chains:
            if chain.hop_count == 0:
                continue
            candidate = Cascade(
                domains=chain.domains,
                origin=origin,
                status=ACTIVE if is_active(chain, thresholds) else DORMANT,
                hop_count=chain.hop_count,
                fire_rate=chain.fire_rate,
                probability_low=chain.probability_low,
                probability_high=chain.probability_high,
                blast_radius=chain.blast_radius,
                onset_window_days=chain.onset_window_days,
                trail=chain.trail,
            )
            existing = by_path.get(chain.domains)
            if existing is None or candidate.fire_rate > existing.fire_rate:
                by_path[chain.domains] = candidate

    active = sorted(
        (c for c in by_path.values() if c.status == ACTIVE),
        key=lambda c: (-c.fire_rate, -c.hop_count),
    )
    dormant = sorted(
        (c for c in by_path.values() if c.status == DORMANT),
        key=lambda c: (-c.probability_high, -c.hop_count),
    )
    origin_counts: dict[Domain, int] = {}
    for c in active:
        origin_counts[c.origin] = origin_counts.get(c.origin, 0) + 1

    weights = connectivity_weights(graph, origin_counts)
    composite = compute_composite(domain_scores, weights, elevated, critical, thresholds)
    exposure = (
        sum(c.blast_radius[0] for c in active),
        sum(c.blast_radius[1] for c in active),
    )
    return CrossDomainState(
        domain_scores=dict(domain_scores),
        elevated=elevated,
        critical=critical,
        active=tuple(active),
        dormant=tuple(dormant),
        weights=weights,
        composite=composite,
        total_exposure=(float(exposure[0]), float(exposure[1])),
    )
