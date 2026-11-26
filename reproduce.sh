#!/usr/bin/env bash
# Reproduce every result, table and figure from the committed scenario encodings.
#
#   bash reproduce.sh tests      # lint, types, unit and golden tests
#   bash reproduce.sh backtest   # E1-E5, E8-E10 -> results/*.json
#   bash reproduce.sh sweep      # E6 seed sweep and E7 threshold sensitivity
#   bash reproduce.sh tables     # README results table from results/*.json
#   bash reproduce.sh figures    # results/figures/*.svg|png from results/*.json
#   bash reproduce.sh all        # everything above, then check_results.py
#
# Requires uv (https://docs.astral.sh/uv/). Dependencies come from uv.lock (hash-pinned).
set -euo pipefail
cd "$(dirname "$0")"

run() { uv run --frozen "$@"; }

do_tests() {
  run ruff check .
  run ruff format --check .
  run mypy --strict src/
  run pytest -q
  run python .github/scripts/check_vocabulary.py
}

do_backtest() {
  run python experiments/run_backtest.py
  run python experiments/baselines.py
  run python experiments/diagnostics.py
}

do_sweep() {
  run python experiments/seed_sweep.py
  run python experiments/sensitivity.py
}

do_tables() { run python experiments/make_tables.py; }
do_figures() { run python experiments/make_figures.py; }

case "${1:-all}" in
  tests) do_tests ;;
  backtest) do_backtest ;;
  sweep) do_sweep ;;
  tables) do_tables ;;
  figures) do_figures ;;
  all)
    t0=$SECONDS; do_tests; t_tests=$((SECONDS - t0))
    t0=$SECONDS; do_backtest; t_backtest=$((SECONDS - t0))
    t0=$SECONDS; do_sweep; t_sweep=$((SECONDS - t0))
    t0=$SECONDS; do_figures; t_figures=$((SECONDS - t0))
    t0=$SECONDS; run python experiments/check_results.py; t_check=$((SECONDS - t0))
    run python experiments/record_runtime.py tests=$t_tests backtest=$t_backtest       sweep=$t_sweep figures=$t_figures check_results=$t_check
    do_tables
    ;;
  *)
    echo "usage: bash reproduce.sh {tests|backtest|sweep|tables|figures|all}" >&2
    exit 2
    ;;
esac
