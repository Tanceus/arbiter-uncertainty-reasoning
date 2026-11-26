"""Record wall-clock seconds of each reproduce.sh step in results/runtime.json.

Called by ``bash reproduce.sh all`` as: record_runtime.py tests=SECONDS backtest=SECONDS ...
The file is machine-dependent and is therefore excluded from check_results.py.
"""

from __future__ import annotations

import os
import sys

import common
import config as C


def main(argv: list[str]) -> None:
    steps = {}
    for arg in argv:
        name, _, value = arg.partition("=")
        steps[name] = int(value)
    common.write_json(
        C.RESULTS_DIR,
        "runtime.json",
        {
            "command": "bash reproduce.sh all",
            "python": ".".join(str(x) for x in sys.version_info[:3]),
            "os": "Windows" if os.name == "nt" else "Linux/macOS",
            "seconds": steps,
            "total_seconds": sum(steps.values()),
        },
    )


if __name__ == "__main__":
    main(sys.argv[1:])
