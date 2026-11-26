# Evaluation protocol

This file defines every metric before it is computed. All numbers reported anywhere in the
repository come from `results/*.json`, produced by the commands listed in each section.
The protocol was fixed before the experiments in `experiments/` were run for this release; the
model itself, the scenario encodings and the thresholds are older (see Limitations in the README).

## Unit of evaluation

The backtest replays the historical events encoded in `scenarios/*.json`. For each event the model
receives the encoded pre-event evidence and produces three kinds of prediction:

| kind | point prediction `m` | interval `[l, h]` | flag `f` |
|---|---|---|---|
| domain | posterior mean of the domain risk node | interval at the nominal level from the three-state posterior | `m >= DOMAIN_ELEVATED_THRESHOLD` |
| cascade | midpoint of the matched chain's interval | Monte Carlo percentile interval of the matched chain | the matched chain is active |
| composite | midpoint of the composite interval | connectivity-weighted composite interval | `m >= DOMAIN_ELEVATED_THRESHOLD` |

A cascade is "matched" by the simulated chain with exactly the expected path, or else by the
highest-fire-rate chain that starts with it. An unmatched cascade is scored as `m = l = h = 0`
and is not flagged. Each prediction is compared with an observed severity `y` in [0, 1] that the
author assigned by hand (`scenarios/*.json`). Index the predictions by `i = 1..n` and let `e(i)`
be the event a prediction belongs to.

What the intervals are intervals of:

* Domain intervals are built at the model's single stated level (`NOMINAL_COVERAGE` in
  `experiments/config.py`; its value is recorded in every results file).
* Cascade intervals are percentile intervals of a simulated chain *probability* (a central mass
  that grows with the number of hops, widened to a minimum width; constants in
  `results/model.json`). They are compared with an observed *severity*.
  This is a mismatch of quantities that the original design made; it is evaluated as designed
  and reported, not repaired.
* Composite intervals have no stated level; they are compared with the same nominal level.

## Metrics

**Interval coverage (E2).** `k = #{i : l_i <= y_i <= h_i}` (closed interval), reported as `k/n`
against the nominal level, with

* a Wilson score interval (Wilson 1927),
* a Clopper-Pearson (exact) interval (Clopper and Pearson 1934; see Brown, Cai and DasGupta
  2001 for a comparison),
* a by-event bootstrap interval (below),
* `k/n` for each event and for each prediction kind.

**Flag recall (E3).** Positives are predictions with `y_i >= MATERIALIZED_SEVERITY_THRESHOLD`.
Flag recall is `#{positives with f_i = 1} / #{positives}`, with a Wilson interval and a
by-event bootstrap interval. Every encoded outcome in this backtest is a positive, so flag
recall is the only flag metric that can be computed (see E9).

**Mean squared error (E4).** `MSE = (1/n) * sum_i (m_i - y_i)^2`. The target `y` is a continuous
severity, not a binary event, so this is a mean squared error and is not called a Brier score.
A by-event bootstrap interval is reported. (The original code also computed a
"bucket error": the mean, over non-empty deciles of `m`, of `|mean m - mean y|`. With a
continuous target and a few dozen predictions falling into a handful of deciles it does not measure
calibration in any standard sense, so it is not reported.)

## Baselines (E5)

Scored on the same targets with the same rules:

* **constant**: `m_i = CONSTANT_PREDICTION` for every prediction.
* **base rate (leave-one-event-out)**: `m_i` = mean observed severity over all predictions of the
  other events.
* **fixed interval**: `[l, h] = FIXED_BASELINE_INTERVAL` for every prediction (interval baseline
  for both).

Baseline flags use the same rule as the model, `m >= DOMAIN_ELEVATED_THRESHOLD`.

## Clustering and the by-event bootstrap

The predictions are not independent: they come from a handful of events, and predictions within an
event share the same evidence, the same Monte Carlo draws and the same author encoding. The
binomial intervals above assume independence and therefore understate uncertainty. As a
complement, the by-event bootstrap resamples the events with replacement (`BOOTSTRAP_REPS`
replicates, generator `default_rng(SEED)`), pools all predictions of the resampled events,
recomputes the statistic, and reports the percentiles of the replicates that bound the central
`CI_LEVEL` mass. With this few clusters the bootstrap distribution is coarse and can itself
understate uncertainty; it is reported alongside, not instead of, the binomial intervals.
Replicates in which a statistic is undefined (no positives) are skipped and the number of usable
replicates is reported.

## Seed sweep (E6)

The backtest is rerun with each seed in `SWEEP_SEEDS` (consecutive seeds starting at `SEED`).
For coverage `k`, flag recall `k` and MSE: mean, sample standard deviation, minimum and maximum
over the runs, plus the headline-seed value. Domain predictions do not depend on the seed; cascade and
composite predictions do.

## Threshold sensitivity (E7)

Coverage and flag recall are recomputed (headline seed) over three one-dimensional grids, each
varying one threshold with the others at their author-chosen values:
`ACTIVE_CASCADE_PROBABILITY_LOW`, `ACTIVE_CASCADE_FIRE_RATE` and `DOMAIN_ELEVATED_THRESHOLD`
(grids in `experiments/config.py`). The full curves are reported. No value is selected.

## Support diagnostic (E8)

For every prediction whose interval does not contain `y`, define the predictive support `S`:

* domain: `[min state value, max state value]`;
* matched cascade: the set of values a Monte Carlo sample of the chain can take, from all lower
  ends multiplied over every hop to the largest upper-end multiplication over the first `k` hops
  (`chain_support` in `simulation/montecarlo.py`);
* unmatched cascade: the point 0;
* composite: `[sum_d w_d * min state value, sum_d w_d * max state value]`, the range of a
  weighted average of state values.

A failure is *outside support* if `y < min S` or `y > max S`. The reported quantity is the
fraction of failures that are outside support. If a failure is outside support, no interval
derived from the model's predictive distribution could have contained the observation, whatever
its nominal level: the undercoverage is structural (discretization and bounded factors). If it is
inside support, the interval is too narrow for its own predictive distribution: the
undercoverage is distributional.

## Specificity (E9)

Specificity and false-positive rate need encoded negatives: domains or cascades that were
judged *not* to materialize. The scenario encodings contain none (every encoded outcome is at or
above the materialization threshold). E9 is therefore PENDING and `results/specificity.json`
records the reason. There are also no negative-control events.

## Graph revision (E10)

The headline evaluation uses the pre-revision causal graph (`PRE_REVISION_EDGES`). A revised graph
that adds the edge financial -> operational was produced after the backtest outcomes had been
seen (`REVISED_EDGES`). All
headline metrics are recomputed on it and labelled "post-hoc: changed after observing outcomes".
It is never used for headline numbers.

## Commands

| file | command |
|---|---|
| `results/model.json`, `results/backtest.json`, `results/headline.json`, `results/graph_comparison.json` | `uv run python experiments/run_backtest.py` |
| `results/baselines.json` | `uv run python experiments/baselines.py` |
| `results/support_diagnostic.json`, `results/specificity.json` | `uv run python experiments/diagnostics.py` |
| `results/seed_sweep.json` | `uv run python experiments/seed_sweep.py` |
| `results/sensitivity.json` | `uv run python experiments/sensitivity.py` |
