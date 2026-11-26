"""Per-domain discrete Bayesian networks.

Each domain has the same three-layer structure:

    factor_1, ..., factor_k  ->  intermediate  ->  risk node

Every node has three states (low, medium, high). Factor priors are uniform. All conditional
probability tables are hand-specified (not learned from data); see docs/method.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

from uncertainty_reasoning.domains import Domain

STATES: tuple[str, str, str] = ("low", "medium", "high")

# Numeric value attached to each state. Every mean and interval endpoint in the domain layer is
# computed from these three values, so domain intervals can never extend above 0.8.
STATE_VALUES: Mapping[str, float] = {"low": 0.2, "medium": 0.5, "high": 0.8}

Posterior = tuple[float, float, float]


@dataclass(frozen=True)
class Topology:
    factors: tuple[str, ...]
    intermediate: str
    risk_node: str


TOPOLOGIES: Mapping[Domain, Topology] = {
    Domain.FINANCIAL: Topology(
        ("liquidity_risk", "credit_exposure", "market_volatility"),
        "financial_stress",
        "financial_risk",
    ),
    Domain.CYBER: Topology(
        ("vulnerability_exposure", "incident_frequency", "control_maturity"),
        "cyber_threat_level",
        "cyber_risk",
    ),
    Domain.OPERATIONAL: Topology(
        ("process_reliability", "supply_chain_fragility", "staffing_adequacy"),
        "operational_disruption",
        "operational_risk",
    ),
    Domain.REGULATORY: Topology(
        ("compliance_gaps", "enforcement_trends", "jurisdictional_complexity"),
        "regulatory_pressure",
        "regulatory_risk",
    ),
    Domain.STRATEGIC: Topology(
        ("market_position", "competitive_pressure", "innovation_pipeline"),
        "strategic_exposure",
        "strategic_risk",
    ),
    Domain.AI_SPECIFIC: Topology(
        (
            "model_drift",
            "agent_decision_risk",
            "training_data_poisoning",
            "vendor_concentration",
            "eu_ai_act_exposure",
            "ai_liability",
        ),
        "ai_governance_gap",
        "ai_specific_risk",
    ),
}

# P(intermediate | mean factor index), where the factor index is 0 (low), 1 (medium), 2 (high)
# and the mean is taken over all factors. Rows: low, medium, high.
COMBINE_LOW_CUTOFF: float = 0.67
COMBINE_HIGH_CUTOFF: float = 1.34
COMBINE_COLUMN_LOW: tuple[float, float, float] = (0.55, 0.30, 0.15)
COMBINE_COLUMN_MEDIUM: tuple[float, float, float] = (0.20, 0.50, 0.30)
COMBINE_COLUMN_HIGH: tuple[float, float, float] = (0.10, 0.30, 0.60)

# P(risk node | intermediate). Columns: intermediate = low, medium, high.
INTERMEDIATE_TO_RISK: tuple[tuple[float, float, float], ...] = (
    (0.60, 0.25, 0.10),
    (0.30, 0.50, 0.30),
    (0.10, 0.25, 0.60),
)


def _uniform_prior_cpd(variable: str) -> TabularCPD:
    return TabularCPD(
        variable=variable,
        variable_card=3,
        values=[[1 / 3], [1 / 3], [1 / 3]],
        state_names={variable: list(STATES)},
    )


def _combine_factors_cpd(factors: tuple[str, ...], intermediate: str) -> TabularCPD:
    n = len(factors)
    values: list[list[float]] = [[], [], []]
    for idx in range(3**n):
        digits = []
        rem = idx
        for _ in factors:
            digits.append(rem % 3)
            rem //= 3
        avg = sum(digits) / n
        if avg < COMBINE_LOW_CUTOFF:
            column = COMBINE_COLUMN_LOW
        elif avg < COMBINE_HIGH_CUTOFF:
            column = COMBINE_COLUMN_MEDIUM
        else:
            column = COMBINE_COLUMN_HIGH
        for row in range(3):
            values[row].append(column[row])
    return TabularCPD(
        variable=intermediate,
        variable_card=3,
        evidence=list(factors),
        evidence_card=[3] * n,
        values=values,
        state_names={intermediate: list(STATES), **{f: list(STATES) for f in factors}},
    )


def _intermediate_to_risk_cpd(intermediate: str, risk_node: str) -> TabularCPD:
    return TabularCPD(
        variable=risk_node,
        variable_card=3,
        evidence=[intermediate],
        evidence_card=[3],
        values=[list(row) for row in INTERMEDIATE_TO_RISK],
        state_names={risk_node: list(STATES), intermediate: list(STATES)},
    )


@dataclass(frozen=True)
class DomainNetwork:
    """A built network for one domain plus its exact-inference engine."""

    domain: Domain
    topology: Topology
    inference: Any  # pgmpy VariableElimination (untyped library)


def build_network(domain: Domain) -> DomainNetwork:
    topology = TOPOLOGIES[domain]
    edges = [(f, topology.intermediate) for f in topology.factors]
    edges.append((topology.intermediate, topology.risk_node))
    model = DiscreteBayesianNetwork(edges)
    cpds = [_uniform_prior_cpd(f) for f in topology.factors]
    cpds.append(_combine_factors_cpd(topology.factors, topology.intermediate))
    cpds.append(_intermediate_to_risk_cpd(topology.intermediate, topology.risk_node))
    model.add_cpds(*cpds)
    if not model.check_model():
        raise ValueError(f"invalid Bayesian network for domain {domain.value}")
    return DomainNetwork(domain, topology, VariableElimination(model))


def build_networks() -> dict[Domain, DomainNetwork]:
    """Build all six networks once; callers pass the result around explicitly."""
    return {d: build_network(d) for d in Domain}


def clean_evidence(network: DomainNetwork, evidence: Mapping[str, str] | None) -> dict[str, str]:
    """Keep only known factors observed in a known state; everything else is ignored."""
    if not evidence:
        return {}
    return {k: v for k, v in evidence.items() if k in network.topology.factors and v in STATES}


def infer_posterior(network: DomainNetwork, evidence: Mapping[str, str] | None) -> Posterior:
    """Exact posterior over the risk node, as (P(low), P(medium), P(high))."""
    observed = clean_evidence(network, evidence)
    result = network.inference.query(
        variables=[network.topology.risk_node],
        evidence=observed or None,
        show_progress=False,
    )
    dist = result.values.flatten()
    return (float(dist[0]), float(dist[1]), float(dist[2]))
