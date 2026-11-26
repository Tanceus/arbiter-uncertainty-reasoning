"""Domain assessment: posterior, mean and interval for one domain given evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from uncertainty_reasoning.bayes.interval import DEFAULT_CONFIDENCE_LEVEL, credible_interval
from uncertainty_reasoning.bayes.network import DomainNetwork, Posterior, infer_posterior
from uncertainty_reasoning.domains import Domain


@dataclass(frozen=True)
class DomainAssessment:
    domain: Domain
    posterior: Posterior
    mean: float
    low: float
    high: float
    confidence_level: float


def assess_domain(
    network: DomainNetwork,
    evidence: Mapping[str, str] | None = None,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> DomainAssessment:
    posterior = infer_posterior(network, evidence)
    mean, low, high = credible_interval(posterior, confidence_level)
    if not (low < mean < high):
        raise ValueError(f"interval invariant violated for {network.domain.value}")
    return DomainAssessment(network.domain, posterior, mean, low, high, confidence_level)
