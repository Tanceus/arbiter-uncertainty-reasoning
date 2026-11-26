"""Domain posteriors and intervals equal the golden outputs exactly."""

from __future__ import annotations

import pytest

from tests.conftest import load_golden
from uncertainty_reasoning.bayes import (
    STATES,
    TOPOLOGIES,
    DomainNetwork,
    assess_domain,
    credible_interval,
)
from uncertainty_reasoning.domains import Domain

BAYES = load_golden("bayes_domain.json")
INTERVALS = load_golden("bayes_credible_interval.json")


def test_topologies_match_golden_input() -> None:
    topo = BAYES["input"]["topologies"]
    assert list(BAYES["input"]["states"]) == list(STATES)
    assert set(topo) == {d.value for d in Domain}
    for d in Domain:
        assert list(TOPOLOGIES[d].factors) == topo[d.value]["factors"]
        assert TOPOLOGIES[d].intermediate == topo[d.value]["intermediate"]
        assert TOPOLOGIES[d].risk_node == topo[d.value]["risk_node"]


def test_case_count() -> None:
    # 5 domains x (1 + 9 + 27 + 1) + ai_specific (1 + 18 + 729 + 1)
    assert len(BAYES["cases"]) == 5 * 38 + 749


@pytest.mark.parametrize("domain", list(Domain), ids=[d.value for d in Domain])
def test_domain_posteriors_exact(domain: Domain, networks: dict[Domain, DomainNetwork]) -> None:
    cases = [c for c in BAYES["cases"] if c["domain"] == domain.value]
    assert cases
    for case in cases:
        a = assess_domain(networks[domain], case["evidence"])
        assert list(a.posterior) == case["posterior"], case["evidence"]
        assert a.mean == case["mean"], case["evidence"]
        assert a.low == case["low"], case["evidence"]
        assert a.high == case["high"], case["evidence"]
        assert a.confidence_level == case["confidence_level"]


def test_credible_interval_exact() -> None:
    assert len(INTERVALS["cases"]) == 56 * 5
    for case in INTERVALS["cases"]:
        post = tuple(case["posterior"])
        assert len(post) == 3
        got = credible_interval((post[0], post[1], post[2]), case["confidence_level"])
        assert got == (case["mean"], case["low"], case["high"]), case
