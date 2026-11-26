"""Every experiment constant. Nothing else lives here.

All randomness in the experiments is drawn from ``numpy.random.default_rng(s)`` where ``s`` is
SEED or a seed derived from it below.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DIR = ROOT / "scenarios"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# The single seed. Monte Carlo runs use default_rng(SEED) per scenario; the bootstrap uses
# default_rng(SEED) as well (a separate generator object).
SEED: int = 42

# Monte Carlo settings for every backtest run.
N_TRIALS: int = 500
MAX_DEPTH: int = 3

# Nominal level of every predictive interval in the model.
NOMINAL_COVERAGE: float = 0.90

# Level of every confidence interval reported for a metric.
CI_LEVEL: float = 0.95

# By-event (cluster) bootstrap.
BOOTSTRAP_REPS: int = 10_000

# Seed sweep (E6): SEED, SEED + 1, ..., SEED + 29.
N_SWEEP_SEEDS: int = 30
SWEEP_SEEDS: tuple[int, ...] = tuple(SEED + i for i in range(N_SWEEP_SEEDS))

# Baselines (E5).
CONSTANT_PREDICTION: float = 0.5
FIXED_BASELINE_INTERVAL: tuple[float, float] = (0.2, 0.8)

# Threshold sensitivity (E7): grids include the author-chosen values (0.08, 0.05, 0.45).
ACTIVE_PROBABILITY_LOW_GRID: tuple[float, ...] = (
    0.0,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
    0.20,
    0.25,
    0.30,
)
ACTIVE_FIRE_RATE_GRID: tuple[float, ...] = (
    0.0,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.30,
    0.40,
    0.50,
)
DOMAIN_ELEVATED_GRID: tuple[float, ...] = (
    0.40,
    0.42,
    0.44,
    0.45,
    0.46,
    0.48,
    0.50,
    0.52,
    0.55,
    0.58,
    0.60,
)

# Graph used for headline numbers, and the post-hoc revision evaluated separately (E10).
HEADLINE_GRAPH: str = "pre_revision"
POST_HOC_GRAPH: str = "revised_post_hoc"
