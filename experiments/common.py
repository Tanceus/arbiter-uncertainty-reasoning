"""Helpers shared by the experiment scripts (I/O, serialization, metric summaries)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import config as C
from uncertainty_reasoning.backtest import (
    CASCADE,
    COMPOSITE,
    DOMAIN,
    Prediction,
    Scenario,
    ScenarioResult,
    all_predictions,
    load_scenarios,
    run_backtest,
)
from uncertainty_reasoning.bayes import DomainNetwork
from uncertainty_reasoning.calibration import (
    Proportion,
    clopper_pearson_interval,
    cluster_bootstrap,
    flag_recall,
    interval_coverage,
    mean_squared_error,
    wilson_interval,
)
from uncertainty_reasoning.domains import Domain
from uncertainty_reasoning.graph import GRAPHS, build_graph
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS, Thresholds

KINDS = (DOMAIN, CASCADE, COMPOSITE)


def out_dir(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=C.RESULTS_DIR, help="output directory")
    path: Path = parser.parse_args().out
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(directory: Path, name: str, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    (directory / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {name}")


def config_snapshot() -> dict[str, Any]:
    return {
        "seed": C.SEED,
        "n_trials": C.N_TRIALS,
        "max_depth": C.MAX_DEPTH,
        "nominal_coverage": C.NOMINAL_COVERAGE,
        "ci_level": C.CI_LEVEL,
        "bootstrap_reps": C.BOOTSTRAP_REPS,
        "headline_graph": C.HEADLINE_GRAPH,
        "post_hoc_graph": C.POST_HOC_GRAPH,
    }


def scenarios() -> tuple[Scenario, ...]:
    return load_scenarios(C.SCENARIO_DIR)


def backtest(
    graph_name: str,
    networks: dict[Domain, DomainNetwork],
    *,
    seed: int = C.SEED,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[ScenarioResult, ...]:
    return run_backtest(
        scenarios(),
        build_graph(GRAPHS[graph_name]),
        networks,
        seed=seed,
        n_trials=C.N_TRIALS,
        max_depth=C.MAX_DEPTH,
        thresholds=thresholds,
    )


def contains(p: Prediction) -> bool:
    return p.predicted_low <= p.observed <= p.predicted_high


def prediction_row(p: Prediction) -> dict[str, Any]:
    return {
        "event": p.scenario_id,
        "kind": p.kind,
        "path": list(p.path),
        "predicted_mean": p.predicted_mean,
        "predicted_low": p.predicted_low,
        "predicted_high": p.predicted_high,
        "observed": p.observed,
        "flagged": p.flagged,
        "matched": p.matched,
        "interval_contains_observed": contains(p),
        "support": list(p.support),
    }


def proportion(prop: Proportion) -> dict[str, Any]:
    return {
        "k": prop.k,
        "n": prop.n,
        "rate": prop.rate,
        "wilson_95": list(wilson_interval(prop.k, prop.n, C.CI_LEVEL)),
        "clopper_pearson_95": list(clopper_pearson_interval(prop.k, prop.n, C.CI_LEVEL)),
    }


def by_event_bootstrap(
    preds: Sequence[Prediction], statistic: Callable[[Sequence[Prediction]], float]
) -> dict[str, Any]:
    low, high, reps = cluster_bootstrap(
        preds,
        lambda p: p.scenario_id,
        statistic,
        n_reps=C.BOOTSTRAP_REPS,
        rng=np.random.default_rng(C.SEED),
        confidence=C.CI_LEVEL,
    )
    return {"ci_95": [low, high], "usable_replicates": len(reps), "replicates": C.BOOTSTRAP_REPS}


def coverage_rate(preds: Sequence[Prediction]) -> float:
    return interval_coverage(preds).rate


def recall_rate(preds: Sequence[Prediction]) -> float:
    return flag_recall(preds, DEFAULT_THRESHOLDS.materialized_severity).rate


def counts(prop: Proportion) -> dict[str, Any]:
    return {
        "k": prop.k,
        "n": prop.n,
        "wilson_95": list(wilson_interval(prop.k, prop.n, C.CI_LEVEL)),
    }


def summarize(preds: Sequence[Prediction], *, bootstrap: bool) -> dict[str, Any]:
    """Coverage, flag recall and MSE with their intervals (definitions: docs/evaluation.md)."""
    threshold = DEFAULT_THRESHOLDS.materialized_severity
    events = list(dict.fromkeys(p.scenario_id for p in preds))
    coverage: dict[str, Any] = {
        **proportion(interval_coverage(preds)),
        "nominal": C.NOMINAL_COVERAGE,
        "per_event": {
            e: counts(interval_coverage([p for p in preds if p.scenario_id == e])) for e in events
        },
        "per_kind": {
            k: counts(interval_coverage([p for p in preds if p.kind == k])) for k in KINDS
        },
    }
    recall: dict[str, Any] = {
        **proportion(flag_recall(preds, threshold)),
        "materialized_threshold": threshold,
        "per_kind": {
            k: counts(flag_recall([p for p in preds if p.kind == k], threshold)) for k in KINDS
        },
    }
    mse: dict[str, Any] = {
        "value": mean_squared_error(preds),
        "per_kind": {k: mean_squared_error([p for p in preds if p.kind == k]) for k in KINDS},
    }
    if bootstrap:
        coverage["by_event_bootstrap"] = by_event_bootstrap(preds, coverage_rate)
        recall["by_event_bootstrap"] = by_event_bootstrap(preds, recall_rate)
        mse["by_event_bootstrap"] = by_event_bootstrap(preds, mean_squared_error)
    return {
        "n_predictions": len(preds),
        "n_events": len(events),
        "interval_coverage": coverage,
        "flag_recall": recall,
        "mean_squared_error": mse,
    }


def predictions_of(results: Sequence[ScenarioResult]) -> tuple[Prediction, ...]:
    return all_predictions(results)
