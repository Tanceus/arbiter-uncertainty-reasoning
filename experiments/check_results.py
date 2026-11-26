"""Regenerate every results/*.json into a temporary directory and compare with the committed files.

Numbers must agree within an absolute tolerance of 1e-9; everything else must be equal.
Exit status 1 on any mismatch, missing file or extra file.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import config as C

SCRIPTS = ("run_backtest.py", "baselines.py", "diagnostics.py", "seed_sweep.py", "sensitivity.py")
TOLERANCE = 1e-9
# Machine-dependent wall-clock timings, written by reproduce.sh, are not regenerated here.
NOT_REGENERATED = frozenset({"runtime.json"})


def compare(a: Any, b: Any, where: str, problems: list[str]) -> None:
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            problems.append(f"{where}: {a!r} != {b!r}")
    elif isinstance(a, int | float) and isinstance(b, int | float):
        if not math.isclose(a, b, rel_tol=0.0, abs_tol=TOLERANCE):
            problems.append(f"{where}: {a!r} != {b!r}")
    elif isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            problems.append(f"{where}: keys differ")
            return
        for k in a:
            compare(a[k], b[k], f"{where}.{k}", problems)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{where}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{where}[{i}]", problems)
    elif a != b:
        problems.append(f"{where}: {a!r} != {b!r}")


def main() -> int:
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        for script in SCRIPTS:
            subprocess.run([sys.executable, str(here / script), "--out", tmp], check=True)
        fresh = {p.name: p for p in Path(tmp).glob("*.json")}
        committed = {
            p.name: p for p in C.RESULTS_DIR.glob("*.json") if p.name not in NOT_REGENERATED
        }
        problems: list[str] = []
        for name in sorted(set(fresh) ^ set(committed)):
            problems.append(f"{name}: present in only one of committed/regenerated")
        for name in sorted(set(fresh) & set(committed)):
            compare(
                json.loads(committed[name].read_text(encoding="utf-8")),
                json.loads(fresh[name].read_text(encoding="utf-8")),
                name,
                problems,
            )
    for p in problems[:50]:
        print(p)
    print(f"check_results: {len(committed)} committed file(s), {len(problems)} mismatch(es)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
