"""Scenario encodings: pre-event evidence and author-assigned outcome severities.

The encodings live as JSON files in ``scenarios/``. Evidence and severities were assigned by
the author by hand from public reporting, with knowledge of the outcomes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uncertainty_reasoning.bayes.network import STATES, TOPOLOGIES
from uncertainty_reasoning.domains import Domain


@dataclass(frozen=True)
class CascadeOutcome:
    path: tuple[Domain, ...]
    severity: float


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    event_date: str
    evidence: Mapping[Domain, Mapping[str, str]]
    domain_outcomes: tuple[tuple[Domain, float], ...]
    cascade_outcomes: tuple[CascadeOutcome, ...]
    composite_severity: float


def _severity(value: Any, where: str) -> float:
    if not isinstance(value, int | float) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{where}: severity must be a number in [0, 1]")
    return float(value)


def parse_scenario(data: Mapping[str, Any]) -> Scenario:
    sid = str(data["id"])
    evidence: dict[Domain, dict[str, str]] = {}
    for dname, factors in data["evidence"].items():
        domain = Domain(dname)
        for factor, state in factors.items():
            if factor not in TOPOLOGIES[domain].factors:
                raise ValueError(f"{sid}: unknown factor {factor!r} for {dname}")
            if state not in STATES:
                raise ValueError(f"{sid}: unknown state {state!r}")
        evidence[domain] = dict(factors)
    outcome = data["outcome"]
    domains = tuple((Domain(k), _severity(v, f"{sid}.{k}")) for k, v in outcome["domains"].items())
    cascades = tuple(
        CascadeOutcome(
            tuple(Domain(x) for x in c["path"]), _severity(c["severity"], f"{sid}.cascade")
        )
        for c in outcome["cascades"]
    )
    return Scenario(
        id=sid,
        name=str(data["name"]),
        event_date=str(data["event_date"]),
        evidence=evidence,
        domain_outcomes=domains,
        cascade_outcomes=cascades,
        composite_severity=_severity(outcome["composite"], f"{sid}.composite"),
    )


def load_scenarios(directory: Path) -> tuple[Scenario, ...]:
    """Load every ``*.json`` scenario in ``directory``, ordered by event date."""
    scenarios = [
        parse_scenario(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(directory.glob("*.json"))
    ]
    if len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("duplicate scenario id")
    return tuple(sorted(scenarios, key=lambda s: s.event_date))
