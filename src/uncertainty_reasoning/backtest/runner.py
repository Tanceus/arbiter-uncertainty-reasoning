"""Backtest: replay each scenario's evidence through the full pipeline and score it.

Per scenario: domain scores come from the Bayesian networks (scenario evidence where given,
prior otherwise); the cross-domain state is computed with a fresh ``default_rng(seed)``; then
three kinds of prediction are scored against the encoded outcomes:

* domain:    posterior mean and 90% interval vs the domain's severity;
* cascade:   the simulated chain matching the expected path (exact path first, else the
             highest-fire-rate chain that starts with it) vs the cascade's severity; an
             unmatched cascade is scored as the point 0 and is not flagged;
* composite: composite interval and its midpoint vs the composite severity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np

from uncertainty_reasoning.backtest.scenarios import Scenario
from uncertainty_reasoning.bayes.assess import assess_domain
from uncertainty_reasoning.bayes.network import STATE_VALUES, DomainNetwork
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.propagation.state import (
    ACTIVE,
    Cascade,
    CrossDomainState,
    compute_state,
)
from uncertainty_reasoning.simulation.montecarlo import DomainScore, chain_support
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS, Thresholds

DOMAIN = "domain"
CASCADE = "cascade"
COMPOSITE = "composite"

MIN_STATE_VALUE: float = min(STATE_VALUES.values())
MAX_STATE_VALUE: float = max(STATE_VALUES.values())


@dataclass(frozen=True)
class Prediction:
    scenario_id: str
    kind: str
    path: tuple[str, ...]
    predicted_mean: float
    predicted_low: float
    predicted_high: float
    observed: float
    flagged: bool
    matched: bool
    support: tuple[float, float]


@dataclass(frozen=True)
class Miss:
    kind: str
    path: tuple[str, ...]
    reason: str  # "not_flagged" | "outside_interval"


@dataclass(frozen=True)
class ScenarioResult:
    scenario_id: str
    predictions: tuple[Prediction, ...]
    state: CrossDomainState
    overall_flagged: bool
    misses: tuple[Miss, ...]


def domain_scores_for(
    scenario: Scenario, networks: Mapping[Domain, DomainNetwork]
) -> dict[Domain, DomainScore]:
    scores: dict[Domain, DomainScore] = {}
    for d in Domain:
        a = assess_domain(networks[d], scenario.evidence.get(d))
        scores[d] = (a.mean, a.low, a.high)
    return scores


def find_matching_cascade(state: CrossDomainState, expected: Sequence[Domain]) -> Cascade | None:
    expected_t = tuple(expected)
    best: Cascade | None = None
    for cascade in (*state.active, *state.dormant):
        if cascade.domains == expected_t:
            return cascade
        if (
            len(cascade.domains) >= len(expected_t)
            and cascade.domains[: len(expected_t)] == expected_t
            and (best is None or cascade.fire_rate > best.fire_rate)
        ):
            best = cascade
    return best


def run_scenario(
    scenario: Scenario,
    graph: nx.DiGraph,
    networks: Mapping[Domain, DomainNetwork],
    *,
    seed: int,
    n_trials: int,
    max_depth: int,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> ScenarioResult:
    scores = domain_scores_for(scenario, networks)
    state = compute_state(
        graph,
        scores,
        rng=np.random.default_rng(seed),
        n_trials=n_trials,
        max_depth=max_depth,
        thresholds=thresholds,
    )
    th = thresholds
    preds: list[Prediction] = []
    misses: list[Miss] = []

    for domain, severity in scenario.domain_outcomes:
        mean, low, high = scores[domain]
        flagged = mean >= th.domain_elevated
        preds.append(
            Prediction(
                scenario.id,
                DOMAIN,
                (domain.value,),
                mean,
                low,
                high,
                severity,
                flagged,
                True,
                (MIN_STATE_VALUE, MAX_STATE_VALUE),
            )
        )
        if severity >= th.materialized_severity and not flagged:
            misses.append(Miss(DOMAIN, (domain.value,), "not_flagged"))
        if not low <= severity <= high:
            misses.append(Miss(DOMAIN, (domain.value,), "outside_interval"))

    for outcome in scenario.cascade_outcomes:
        path = tuple(d.value for d in outcome.path)
        match = find_matching_cascade(state, outcome.path)
        if match is None:
            preds.append(
                Prediction(
                    scenario.id,
                    CASCADE,
                    path,
                    0.0,
                    0.0,
                    0.0,
                    outcome.severity,
                    False,
                    False,
                    (0.0, 0.0),
                )
            )
            if outcome.severity >= th.materialized_severity:
                misses.append(Miss(CASCADE, path, "not_flagged"))
            continue
        low, high = match.probability_low, match.probability_high
        flagged = match.status == ACTIVE
        preds.append(
            Prediction(
                scenario.id,
                CASCADE,
                path,
                (low + high) / 2.0,
                low,
                high,
                outcome.severity,
                flagged,
                True,
                chain_support(graph, scores, match.domains),
            )
        )
        if outcome.severity >= th.materialized_severity and not flagged:
            misses.append(Miss(CASCADE, path, "not_flagged"))
        if not low <= outcome.severity <= high:
            misses.append(Miss(CASCADE, path, "outside_interval"))

    comp = state.composite
    comp_flagged = comp.mean >= th.domain_elevated
    support = (
        sum(state.weights[d] * MIN_STATE_VALUE for d in state.weights),
        sum(state.weights[d] * MAX_STATE_VALUE for d in state.weights),
    )
    preds.append(
        Prediction(
            scenario.id,
            COMPOSITE,
            ("composite",),
            comp.mean,
            comp.low,
            comp.high,
            scenario.composite_severity,
            comp_flagged,
            True,
            support,
        )
    )
    if scenario.composite_severity >= th.materialized_severity:
        if not comp_flagged:
            misses.append(Miss(COMPOSITE, ("composite",), "not_flagged"))
        if not comp.low <= scenario.composite_severity <= comp.high:
            misses.append(Miss(COMPOSITE, ("composite",), "outside_interval"))

    overall = all(
        p.flagged
        for p in preds
        if p.kind in (DOMAIN, CASCADE) and p.observed >= th.materialized_severity
    )
    return ScenarioResult(scenario.id, tuple(preds), state, overall, tuple(misses))


def run_backtest(
    scenarios: Sequence[Scenario],
    graph: nx.DiGraph,
    networks: Mapping[Domain, DomainNetwork],
    *,
    seed: int,
    n_trials: int,
    max_depth: int,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[ScenarioResult, ...]:
    """Run every scenario; each one gets its own ``default_rng(seed)``."""
    return tuple(
        run_scenario(
            s,
            graph,
            networks,
            seed=seed,
            n_trials=n_trials,
            max_depth=max_depth,
            thresholds=thresholds,
        )
        for s in scenarios
    )


def all_predictions(results: Sequence[ScenarioResult]) -> tuple[Prediction, ...]:
    return tuple(p for r in results for p in r.predictions)
