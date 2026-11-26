"""Shared fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from uncertainty_reasoning.bayes import DomainNetwork, build_networks
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph import PRE_REVISION_EDGES, REVISED_EDGES, CausalEdge

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).resolve().parent / "golden"
SCENARIO_DIR = ROOT / "scenarios"

# Golden files name the two graphs by edge count.
GOLDEN_GRAPHS: dict[str, tuple[CausalEdge, ...]] = {
    "graph_7_edges": PRE_REVISION_EDGES,
    "graph_8_edges": REVISED_EDGES,
}

# Tolerance for seeded Monte Carlo quantities (deterministic code is compared exactly).
MC_TOL = 1e-12


def load_golden(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((GOLDEN / name).read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="session")
def networks() -> dict[Domain, DomainNetwork]:
    return build_networks()
