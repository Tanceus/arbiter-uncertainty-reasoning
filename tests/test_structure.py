"""Structural rules: thresholds live in one module; the package has no global mutable state."""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "src" / "uncertainty_reasoning"
THRESHOLD_MODULE = PKG / "thresholds.py"
FORBIDDEN_IMPORTS = {"asyncio", "sqlalchemy", "fastapi", "neo4j", "redis", "random"}


def _module_assignments(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in tree.body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        names.extend(t.id for t in targets if isinstance(t, ast.Name))
    return names


def test_thresholds_defined_only_in_threshold_module() -> None:
    offenders = {
        str(p.relative_to(PKG)): [n for n in _module_assignments(p) if "THRESHOLD" in n]
        for p in PKG.rglob("*.py")
        if p != THRESHOLD_MODULE
    }
    assert {k: v for k, v in offenders.items() if v} == {}
    assert "DOMAIN_ELEVATED_THRESHOLD" in _module_assignments(THRESHOLD_MODULE)


def test_threshold_module_docstring() -> None:
    doc = ast.get_docstring(ast.parse(THRESHOLD_MODULE.read_text(encoding="utf-8"))) or ""
    assert (
        "author-chosen before evaluation; not tuned; sensitivity reported in "
        "results/sensitivity.json" in doc
    )


def test_no_global_statement_or_async_or_service_imports() -> None:
    for path in PKG.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Global | ast.Nonlocal), path
            assert not isinstance(node, ast.AsyncFunctionDef | ast.Await), path
            if isinstance(node, ast.Import):
                roots = {a.name.split(".")[0] for a in node.names}
                assert not roots & FORBIDDEN_IMPORTS, (path, roots)
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS, (path, node.module)
