"""Scenario files: every evidence fact carries exactly one hindsight-audit judgment."""

from __future__ import annotations

import json

import pytest

from tests.conftest import SCENARIO_DIR

FILES = sorted(SCENARIO_DIR.glob("*.json"))
ALLOWED = {"yes", "no", "uncertain"}


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_evidence_audit_covers_every_fact(path: object) -> None:
    assert hasattr(path, "read_text")
    data = json.loads(path.read_text(encoding="utf-8"))  # type: ignore[attr-defined]
    audit = data["evidence_audit"]
    assert audit["judged_by"] == "author"
    judgments = audit["judgments"]
    assert set(judgments) == set(data["evidence"])
    for domain, factors in data["evidence"].items():
        assert set(judgments[domain]) == set(factors), (path, domain)
        assert set(judgments[domain].values()) <= ALLOWED, (path, domain)
