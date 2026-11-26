"""Every random draw in src/ comes from a Generator made by numpy.random.default_rng.

Fails if any module under src/ calls numpy.random.<anything> other than default_rng, imports
anything but default_rng/Generator from numpy.random, or imports the standard `random` module.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
ALLOWED_CALLS = {"default_rng"}
ALLOWED_IMPORTS = {"default_rng", "Generator"}


def _dotted(node: ast.expr) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def violations(source: str) -> list[str]:
    tree = ast.parse(source)
    numpy_aliases = {"numpy"}
    random_aliases: set[str] = set()
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "random" or a.name.startswith("random."):
                    found.append(f"import {a.name}")
                if a.name == "numpy":
                    numpy_aliases.add(a.asname or "numpy")
                if a.name == "numpy.random":
                    random_aliases.add(a.asname or "numpy.random")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "random":
                found.append("from random import ...")
            if node.module == "numpy.random":
                found.extend(
                    f"from numpy.random import {a.name}"
                    for a in node.names
                    if a.name not in ALLOWED_IMPORTS
                )
            if node.module == "numpy":
                for a in node.names:
                    if a.name == "random":
                        random_aliases.add(a.asname or "random")
    prefixes = {f"{n}.random" for n in numpy_aliases} | random_aliases
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            for prefix in prefixes:
                rest = name[len(prefix) + 1 :]
                if name.startswith(prefix + ".") and rest not in ALLOWED_CALLS:
                    found.append(f"call {name}")
    return found


def test_checker_detects_bad_patterns() -> None:
    assert violations("import random\n")
    assert violations("from random import random\n")
    assert violations("import numpy as np\nnp.random.seed(1)\n")
    assert violations("import numpy as np\nx = np.random.uniform(0, 1)\n")
    assert violations("from numpy import random as r\nr.normal()\n")
    assert violations("from numpy.random import uniform\n")
    assert not violations("import numpy as np\nrng = np.random.default_rng(0)\n")
    assert not violations("import numpy as np\ndef f(r: np.random.Generator) -> None: ...\n")


def test_src_uses_only_default_rng() -> None:
    files = sorted(SRC.rglob("*.py"))
    assert files
    bad = {str(p.relative_to(SRC)): v for p in files if (v := violations(p.read_text("utf-8")))}
    assert bad == {}
