# Uncertainty-Aware Probabilistic Reasoning with Interval-Coverage Evaluation

[![ci](https://github.com/Tanceus/arbiter-uncertainty-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/Tanceus/arbiter-uncertainty-reasoning/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey.svg)](LICENSE)

Do the predictive intervals of a hand-specified Bayesian-network and Monte Carlo cascade model
contain the outcomes of historical events as often as their nominal level claims?

## Why it matters

A point estimate of risk says nothing about how uncertain it is. When stress in one domain
propagates to others, that uncertainty compounds at every step of the cascade. An interval is
only useful if its coverage is measured against outcomes; it cannot be assumed from how the
interval was constructed.

## Method

```mermaid
flowchart LR
    A[Encoded pre-event evidence] --> B[Bayesian network per domain]
    B --> C[Posterior and interval per domain]
    C --> D[Hand-specified causal graph]
    D --> E[Monte Carlo cascades]
    C --> F[Connectivity-weighted composite]
    E --> F
    C --> G[Backtest against outcomes]
    E --> G
    F --> G
```

1. One discrete Bayesian network per risk domain maps observed factor states to an exact
   posterior over low / medium / high risk (variable elimination, pgmpy).
2. Each posterior gives a mean and a central interval over the numeric state values.
3. A hand-specified directed graph links the domains; Monte Carlo simulation samples cascade
   chains from every elevated domain and summarises each chain by a percentile interval.
4. Domain intervals are combined into a composite interval weighted by graph connectivity and
   widened as more domains are elevated.
5. A backtest replays encoded pre-event evidence for historical events and scores every
   interval against author-assigned outcome severities. Equations: [docs/method.md](docs/method.md);
   metric definitions: [docs/evaluation.md](docs/evaluation.md).

## Results

<!-- generated:results:start -->
On every headline metric the engine is matched or beaten by a trivial baseline: coverage 10/23 vs 11/23 for a fixed [0.2, 0.8] interval; MSE 0.1945 vs 0.1095 for a constant 0.5. Diagnosis: the predictive support of a domain prediction is the state values {0.2, 0.5, 0.8} (cascade and composite predictions are capped too, at 0.416 and 0.800 among the misses), and all 13 misses lie above that support, so the undercoverage is structural: a support ceiling (0.8 for domains), not intervals that are merely too narrow.

The intervals contain the observed severity for 10 of 23 predictions (0.435) against a nominal 0.90. The 23 predictions come from 5 events. Graph: pre-revision; seed 42; 500 Monte Carlo trials per chain.

| metric | value | 95% CI | baseline | n |
|---|---|---|---|---|
| interval coverage (nominal 0.90) | 10/23 = 0.435 | 0.256 to 0.632 (Wilson); 0.232 to 0.655 (Clopper-Pearson); 0.227 to 0.560 (by-event bootstrap) | 11/23 = 0.478 (fixed [0.2, 0.8] interval) | 23 |
| flag recall | 21/23 = 0.913 | 0.732 to 0.976 (Wilson); 0.840 to 1.000 (by-event bootstrap) | 23/23 (constant 0.5); 23/23 (leave-one-event-out mean) | 23 |
| mean squared error | 0.1945 | 0.1753 to 0.2120 (by-event bootstrap) | 0.1095 (constant 0.5); 0.0092 (leave-one-event-out mean) | 23 |

Coverage by kind: domain 6/12; cascade 0/6; composite 4/5. Every target is a positive, so a rule that flags everything reaches 23/23 flag recall; the baselines do exactly that and also beat the model on coverage and mean squared error. Binomial intervals treat the predictions as independent; they are clustered in 5 events, so these intervals are too narrow (see [docs/evaluation.md](docs/evaluation.md)). Values rounded for display; full precision in `results/*.json`.

**Seed sweep** (30 seeds, 42 to 71): coverage 10 of 23 for every seed, flag recall 21 of 23 for every seed, mean squared error 0.1936 to 0.1968 (mean 0.1955, sd 0.0007).

**Graph revised after observing outcomes** (post-hoc: changed after observing outcomes; 8 edges, adds financial to operational): coverage 10/23, flag recall 22/23, mean squared error 0.1865. Not used for any headline number.

![Coverage per event](results/figures/f2_coverage_per_scenario.svg)

*F2. Interval coverage per event with 95% Wilson intervals; dashed line: nominal level 0.90.*

![Predicted vs observed](results/figures/f3_predicted_vs_observed.svg)

*F3. Point prediction and interval against the author-assigned observed severity; diamonds mark intervals that miss (points nudged horizontally by kind to reduce overlap).*
<!-- generated:results:end -->

Further figures (all generated from `results/*.json` by `experiments/make_figures.py`):
seed sweep (F4), threshold sensitivity (F5) and the support diagnostic (F6) in
[results/figures/](results/figures/).

## Reproduce

```bash
uv sync --frozen            # dependencies from uv.lock (hash-pinned)
bash reproduce.sh all       # tests, experiments, figures, check_results, README tables
```

Individual steps:

```bash
bash reproduce.sh tests     # ruff, ruff format --check, mypy --strict, pytest, vocabulary check
bash reproduce.sh backtest  # results/model.json, backtest.json, headline.json, graph_comparison.json,
                            # baselines.json, support_diagnostic.json, specificity.json
bash reproduce.sh sweep     # results/seed_sweep.json, results/sensitivity.json
bash reproduce.sh figures   # results/figures/*.svg and *.png
bash reproduce.sh tables    # generated blocks in README.md, docs/method.md, DATASETS.md
uv run python experiments/check_results.py   # regenerate results in a temp dir, compare to committed
```

<!-- generated:runtime:start -->
Expected runtime: about 7 minutes for `bash reproduce.sh all` (measured: tests 35 s, backtest 68 s, sweep 131 s, figures 5 s, check_results 197 s; Python 3.13.0 on Windows). Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).
<!-- generated:runtime:end -->

Every random draw comes from `numpy.random.default_rng` seeded from the single constant `SEED`
in [experiments/config.py](experiments/config.py). The extracted code is tested for equality
against golden outputs of the original implementation ([tests/golden/](tests/golden/)).

## Limitations

<!-- generated:limitations:start -->
- **Undercoverage is structural.** 13 of 13 interval misses lie outside the predictive support. Domain intervals are built on three state values, so no domain interval can reach an observed severity above the highest state value (6 misses). Cascade intervals describe a simulated chain probability but are scored against a severity (6 misses). Widening the nominal level would not fix either.
- **Small, clustered sample.** 23 predictions from 5 events; predictions within an event share evidence, random draws and the author's encoding. All confidence intervals are wide, and the binomial ones are too narrow.
- **Low power.** Target severities cluster tightly (leave-one-event-out mean MSE 0.0092), so this evaluation has little power to distinguish forecasters.
- **Hand-specified structure and parameters.** Network structure, conditional probability tables, state values, graph edges and edge probabilities were set by the author, not learned from data.
- **Hindsight in the encodings.** Evidence states and outcome severities were assigned by the author after the events, with knowledge of the outcomes. The encodings are published in [scenarios/](scenarios/) so they can be inspected.
- **Hindsight audit of the evidence.** Of 42 encoded evidence facts, 13 were judged knowable before the event, 29 were hindsight or uncertain (2 hindsight, 27 uncertain); the cited sources for 2008 and SolarWinds include none clearly dated before the event (they are post-event or same-day documents). Judgments are the author's, recorded per fact in `evidence_audit` in [scenarios/](scenarios/).
- **Recall only; no negatives.** 0 encoded negatives and no negative-control events, so specificity and false-positive rate are PENDING and flag recall alone cannot separate the model from a rule that flags everything.
- **Well-known events, not pre-registered.** The 5 events are famous crises, chosen after the fact; the evaluation protocol was written before this release's experiments were run, but the model, encodings and thresholds are older.
- **Author-chosen thresholds.** Thresholds other than 0.45, 0.04 and 0.08 (the elevated-domain threshold, the compounding margin and the minimum composite width) have no documented pre-evaluation record; the active-cascade threshold on the lower probability bound, also 0.08, is among the undocumented ones. Sensitivity curves: F5 in [results/figures](results/figures/).
- **Post-hoc graph change.** One causal edge (financial to operational) was added after a miss in the backtest was seen. It is reported separately and excluded from headline numbers.
<!-- generated:limitations:end -->

## Related work

- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability.
  *Monthly Weather Review*, 78(1), 1-3. doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.
  The Brier score is defined for binary events; the target here is a continuous severity, so
  the squared-error metric is reported as mean squared error.
- Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and
  estimation. *Journal of the American Statistical Association*, 102(477), 359-378.
  doi:10.1198/016214506000001437. Proper scoring rules and interval scoring.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference.
  *Journal of the American Statistical Association*, 22(158), 209-212.
  doi:10.1080/01621459.1927.10502953. Score interval used for coverage and recall.
- Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits
  illustrated in the case of the binomial. *Biometrika*, 26(4), 404-413.
  doi:10.1093/biomet/26.4.404. Exact interval reported alongside Wilson.
- Brown, L. D., Cai, T. T., and DasGupta, A. (2001). Interval estimation for a binomial
  proportion. *Statistical Science*, 16(2), 101-133. doi:10.1214/ss/1009213286.
  Comparison of binomial intervals at small n.
- Koller, D., and Friedman, N. (2009). *Probabilistic Graphical Models: Principles and
  Techniques*. MIT Press. ISBN 9780262013192. Reference for discrete Bayesian networks and
  exact inference by variable elimination.
- Pearl, J. (2009). *Causality*. Cambridge University Press. doi:10.1017/CBO9780511803161.
  Background on directed causal graphs; the cascade graph here is a hand-specified propagation
  model, not an identified causal model.
- Ankan, A., and Panda, A. (2015). pgmpy: Probabilistic graphical models using Python.
  *Proceedings of the Python in Science Conference*, 6-11. doi:10.25080/Majora-7b98e3ed-001.
  Library used for exact inference.

## Citation

```bibtex
@software{nalawade_uncertainty_reasoning,
  author  = {Nalawade, Tanishq},
  title   = {Uncertainty-Aware Probabilistic Reasoning with Interval-Coverage Evaluation},
  url     = {https://github.com/Tanceus/arbiter-uncertainty-reasoning},
  license = {Apache-2.0}
}
```

See also [CITATION.cff](CITATION.cff), [DATASETS.md](DATASETS.md) and [LICENSE](LICENSE).

AI assistance: the code extraction, tests, experiment scripts and documentation in this release
were written with the help of an AI coding assistant (Claude, Anthropic) under the author's
direction; the original model, the scenario encodings and the hindsight judgments are the author's.

Code and evaluation release. No manuscript submitted.
