# Method

Symbols are defined here; their values are in the generated table at the end (from
`results/model.json`, written by `experiments/run_backtest.py`). Code references are to
`src/uncertainty_reasoning/`.

## 1. Domain Bayesian networks (`bayes/network.py`)

Each domain $d$ has factors $F_1, \dots, F_k$, an intermediate node $I$ and a risk node $R$, all
with states $s \in \{\text{low}, \text{medium}, \text{high}\}$ indexed $0, 1, 2$. The structure is
$F_j \to I \to R$ for every factor. All tables are hand-specified:

* factor priors are uniform: $P(F_j = s) = 1/3$;
* $P(I \mid F_1, \dots, F_k)$ depends only on the mean factor index
  $\bar a = \frac{1}{k}\sum_j \mathrm{idx}(F_j)$: the column is $c_{low}$ if $\bar a < t_1$,
  $c_{med}$ if $t_1 \le \bar a < t_2$, and $c_{high}$ otherwise;
* $P(R \mid I)$ is a fixed $3 \times 3$ table.

Given evidence $e$ (observed states for some factors; unknown factors or states are ignored),
the posterior $p(s) = P(R = s \mid e)$ is computed exactly by variable elimination (pgmpy).

## 2. Posterior mean and interval (`bayes/interval.py`)

Each state has a numeric value $v(s)$. With confidence level $\gamma$ and $\alpha = (1-\gamma)/2$:

$$\mu = \sum_s p(s)\, v(s), \qquad C(s) = \sum_{v(s') \le v(s)} p(s'), \qquad
Q(q) = v\big(\min\{s : C(s) \ge q\}\big),$$

$$l = Q(\alpha), \qquad h = Q(1 - \alpha).$$

Fallback rules force $l < \mu < h$: if $l \ge \mu$, $l$ becomes the largest state value below
$\mu$ (or $\max(0, \mu - \delta_1)$ if none); if $h \le \mu$, $h$ becomes the smallest state value
above $\mu$ (or $\min(1, \mu + \delta_1)$ if none); if still $l \ge h$, $l = \max(0, \mu-\delta_2)$
and $h = \min(1, \mu+\delta_2)$ (after the first two rules this case cannot occur).

Consequence. Endpoints are state values unless $\mu$ reaches the top state value. For a domain
risk node $P(R = \text{high} \mid e) \le P(R = \text{high} \mid I = \text{high}) < 1$, so
$\mu < v(\text{high})$ and $h \le v(\text{high})$ for every domain interval. Any observed severity
above $v(\text{high})$ is outside every domain interval regardless of $\gamma$.

## 3. Causal graph and Monte Carlo cascades (`graph/`, `simulation/montecarlo.py`)

The graph has directed edges $u \to v$ with probability intervals $[\pi^{lo}_{uv}, \pi^{hi}_{uv}]$.
For an origin $o$, every simple path $x_0 = o, x_1, \dots, x_H$ with $1 \le H \le D$ is enumerated
depth-first (successors in edge order). In each of $N$ trials and for each path:

$$c \leftarrow U(l_o, h_o); \quad \text{for } j = 1..H:\;
\pi_j \sim U(\pi^{lo}, \pi^{hi})_{x_{j-1} x_j},\;
\phi_j \sim U(l_{x_j}, h_{x_j}),\; c \leftarrow c\,\pi_j \phi_j,$$

and hop $j$ fires if an independent $U(0,1)$ draw is at most $\pi_j$; the trial stops at the
first hop that does not fire (so $c$ keeps the factors drawn up to that hop). The recorded sample
is $\min(\max(c, 0), 1)$; the fire rate is the fraction of trials in which every hop fired.

The chain interval uses percentiles of the $N$ samples:

$$m_H = a + b(H - 1), \quad
l = \mathrm{pct}\big(\max(f, b_{lo} - m_H)\big), \quad
h = \mathrm{pct}\big(\min(g, b_{hi} + m_H)\big),$$

followed by a compounding minimum width $w_H = w_0 + w_1 H^{\rho}$: if $h - l < w_H$, then
$h \leftarrow \min(1, \max(h, l + w_H))$ and $l \leftarrow \max(0, h - w_H)$.
A chain is active if $l \ge \tau_p$ or its fire rate is at least $\tau_f$.

Every elevated domain ($\mu_d \ge \tau_e$) is used as an origin, in fixed domain order, all
drawing from one generator `default_rng(seed)`. When two origins produce the same path, the
version with the higher fire rate is kept.

## 4. Connectivity-weighted composite (`propagation/state.py`)

With out- and in-degree in the graph and $a(d)$ the number of active cascades originating in $d$:

$$\mathrm{raw}(d) = \beta_0 + \beta_{out}\,\mathrm{out}(d) + \beta_{in}\,\mathrm{in}(d)
+ \beta_{act}\, a(d), \qquad w_d = \frac{\mathrm{raw}(d)}{\sum_{d'} \mathrm{raw}(d')}.$$

$$L = \sum_d w_d\, l_d, \qquad U = \sum_d w_d\, h_d.$$

## 5. Compounding margin

With $E$ the elevated domains and $K$ the critical domains ($\mu_d \ge \tau_c$):

$$M = \kappa \max(0, |E| - 1) + \kappa\, \mathbb{1}[|K| \ge 2], \qquad
W^\ast = \max(U - L + M,\; W_{min}).$$

If $W^\ast > U - L$, both ends move out by $\Delta = (W^\ast - (U - L))/2$, clipped to $[0, 1]$:
$L \leftarrow \max(0, L - \Delta)$, $U \leftarrow \min(1, U + \Delta)$. The composite point
prediction is the midpoint $(L + U)/2$. The same idea (more uncertainty as more steps compound)
appears in the cascade minimum width $w_H$, which grows with the number of hops.

## 6. Backtest (`backtest/runner.py`)

For each scenario: domain scores from the networks (scenario evidence where encoded, prior
otherwise), the cross-domain state with a fresh `default_rng(seed)`, then domain, cascade and
composite predictions scored as defined in [evaluation.md](evaluation.md). A domain or composite is
flagged when its point prediction is at least $\tau_e$; a cascade is flagged when its matched chain
is active. Outcomes with severity at least $\tau_y$ count as materialized.

## Constants

<!-- generated:constants:start -->
| symbol | value |
|---|---|
| state values $v(s)$ | low 0.2, medium 0.5, high 0.8 |
| confidence level $\gamma$ | 0.9 |
| fallback half-widths $\delta_1, \delta_2$ | 0.1, 0.15 |
| combine cut-offs $t_1, t_2$ | 0.67, 1.34 |
| combine columns $c_{low}, c_{med}, c_{high}$ | [0.55, 0.3, 0.15]; [0.2, 0.5, 0.3]; [0.1, 0.3, 0.6] |
| $P(R \mid I)$ rows (R = low, medium, high) | [0.6, 0.25, 0.1]; [0.3, 0.5, 0.3]; [0.1, 0.25, 0.6] |
| trials $N$, max hops $D$ | 500, 3 |
| percentile base $b_{lo}, b_{hi}$ | 5.0, 95.0 |
| percentile margin $a, b$ | 2.0, 2.0 |
| percentile clamp $f, g$ | 0.5, 99.5 |
| minimum width $w_0, w_1, \rho$ | 0.06, 0.1, 1.2 |
| weights $\beta_0, \beta_{out}, \beta_{in}, \beta_{act}$ | 1.0, 0.5, 0.25, 0.3 |
| thresholds $\tau_e, \tau_c$ | 0.45, 0.7 |
| thresholds $\tau_p, \tau_f$ | 0.08, 0.05 |
| composite $\kappa$, $W_{min}$ | 0.04, 0.08 |
| materialized severity $\tau_y$ | 0.6 |

| graph | edges (from, to, $\pi_{lo}$, $\pi_{hi}$) |
|---|---|
| `pre_revision` | cyber to operational [0.35, 0.65]; operational to financial [0.25, 0.55]; financial to regulatory [0.2, 0.45]; ai_specific to cyber [0.3, 0.6]; ai_specific to operational [0.25, 0.5]; cyber to financial [0.15, 0.4]; strategic to financial [0.2, 0.45] |
| `revised_post_hoc` | cyber to operational [0.35, 0.65]; operational to financial [0.25, 0.55]; financial to regulatory [0.2, 0.45]; ai_specific to cyber [0.3, 0.6]; ai_specific to operational [0.25, 0.5]; cyber to financial [0.15, 0.4]; financial to operational [0.3, 0.6]; strategic to financial [0.2, 0.45] |
<!-- generated:constants:end -->
