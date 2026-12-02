"""Write every generated block in README.md, docs/method.md and DATASETS.md.

Numbers come only from results/*.json (and, for DATASETS.md, the scenario files). A block is the
text between ``<!-- generated:NAME:start -->`` and ``<!-- generated:NAME:end -->``. Values are
rounded for display only; full precision is in results/*.json.

    uv run python experiments/make_tables.py          # rewrite the blocks
    uv run python experiments/make_tables.py --check  # exit 1 if any block is stale
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

import config as C

README = C.ROOT / "README.md"
METHOD = C.ROOT / "docs" / "method.md"
DATASETS = C.ROOT / "DATASETS.md"


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((C.RESULTS_DIR / name).read_text(encoding="utf-8"))
    return data


def r3(x: float) -> str:
    return f"{x:.3f}"


def r4(x: float) -> str:
    return f"{x:.4f}"


def ci(pair: list[float], fmt: Any = r3) -> str:
    return f"{fmt(pair[0])} to {fmt(pair[1])}"


def frac(d: dict[str, Any]) -> str:
    return f"{d['k']}/{d['n']} = {r3(d['k'] / d['n'])}"


def misses_phrase(count: int, total: int) -> str:
    return f"all {total} misses" if count == total else f"{count} of the {total} misses"


def span(stat: dict[str, Any], n: int) -> str:
    lo, hi = int(stat["min"]), int(stat["max"])
    return f"{lo} of {n} for every seed" if lo == hi else f"{lo} to {hi} of {n}"


def results_block() -> str:
    h = load("headline.json")
    b = {r["name"].split(" (")[0]: r for r in load("baselines.json")["rows"]}
    s = load("seed_sweep.json")
    d = load("support_diagnostic.json")
    g = load("graph_comparison.json")
    cov, rec, mse = h["interval_coverage"], h["flag_recall"], h["mean_squared_error"]
    cfg = h["config"]
    level = int(round(cfg["ci_level"] * 100))
    n, n_events = h["n_predictions"], h["n_events"]
    const, base = b["constant 0.5"], b["base rate"]
    fixed = load("baselines.json")["config"]["fixed_interval"]
    nominal = cov["nominal"]
    # The opening claim is checked against the JSON, not assumed.
    if not (
        const["interval_coverage"]["k"] >= cov["k"]
        and const["mean_squared_error"]["value"] <= mse["value"]
        and const["flag_recall"]["k"] >= rec["k"]
    ):
        raise SystemExit("README claim 'matched or beaten by a trivial baseline' no longer holds")
    states = sorted(load("model.json")["state_values"].values())
    failures = d["failures"]
    above = sum(1 for f in failures if f["observed"] > f["support"][1])
    cap = {
        kind: max(f["support"][1] for f in failures if f["kind"] == kind)
        for kind in ("cascade", "composite")
        if any(f["kind"] == kind for f in failures)
    }
    support_set = "{" + ", ".join(str(v) for v in states) + "}"
    lines = [
        f"On every headline metric the engine is matched or beaten by a trivial baseline: "
        f"coverage {cov['k']}/{n} vs {const['interval_coverage']['k']}/{n} for a fixed "
        f"[{fixed[0]}, {fixed[1]}] interval; MSE {r4(mse['value'])} vs "
        f"{r4(const['mean_squared_error']['value'])} for a constant "
        f"{const['point_prediction']}. "
        f"Diagnosis: the predictive support of a domain prediction is the state values "
        f"{support_set} (cascade and composite predictions are capped too, at "
        f"{r3(cap['cascade'])} and {r3(cap['composite'])} among the misses), and "
        f"{misses_phrase(above, d['n_failures'])} lie above that support, so the "
        "undercoverage is structural: a support ceiling "
        f"({states[-1]} for domains), not intervals that are merely too narrow.",
        "",
        f"The intervals contain the observed severity for {cov['k']} of {n} predictions "
        f"({r3(cov['rate'])}) against a nominal {nominal:.2f}. The {n} predictions come from "
        f"{n_events} events. Graph: pre-revision; seed {cfg['seed']}; {cfg['n_trials']} Monte "
        "Carlo trials per chain.",
        "",
        f"| metric | value | {level}% CI | baseline | n |",
        "|---|---|---|---|---|",
        f"| interval coverage (nominal {nominal:.2f}) | {frac(cov)} | "
        f"{ci(cov['wilson_95'])} (Wilson); {ci(cov['clopper_pearson_95'])} (Clopper-Pearson); "
        f"{ci(cov['by_event_bootstrap']['ci_95'])} (by-event bootstrap) | "
        f"{frac(const['interval_coverage'])} (fixed [{fixed[0]}, {fixed[1]}] interval) | {n} |",
        f"| flag recall | {frac(rec)} | {ci(rec['wilson_95'])} (Wilson); "
        f"{ci(rec['by_event_bootstrap']['ci_95'])} (by-event bootstrap) | "
        f"{const['flag_recall']['k']}/{n} (constant {const['point_prediction']}); "
        f"{base['flag_recall']['k']}/{n} (leave-one-event-out mean) | {n} |",
        f"| mean squared error | {r4(mse['value'])} | "
        f"{ci(mse['by_event_bootstrap']['ci_95'], r4)} (by-event bootstrap) | "
        f"{r4(const['mean_squared_error']['value'])} (constant {const['point_prediction']}); "
        f"{r4(base['mean_squared_error']['value'])} (leave-one-event-out mean) | {n} |",
        "",
        "Coverage by kind: "
        + "; ".join(f"{k} {v['k']}/{v['n']}" for k, v in cov["per_kind"].items())
        + ". Every target is a positive, so a rule that flags everything reaches "
        f"{n}/{n} flag recall; the baselines do exactly that and also beat the model on "
        "coverage and mean squared error. Binomial intervals treat the predictions as "
        f"independent; they are clustered in {n_events} events, so these intervals are too "
        "narrow (see [docs/evaluation.md](docs/evaluation.md)). Values rounded for display; "
        "full precision in `results/*.json`.",
        "",
    ]
    sm = s["summary"]
    lines.append(
        f"**Seed sweep** ({s['n_seeds']} seeds, {s['config']['seeds'][0]} to "
        f"{s['config']['seeds'][-1]}): coverage {span(sm['coverage_k'], n)}, flag recall "
        f"{span(sm['flag_recall_k'], n)}, mean squared error "
        f"{r4(sm['mean_squared_error']['min'])} to {r4(sm['mean_squared_error']['max'])} "
        f"(mean {r4(sm['mean_squared_error']['mean'])}, sd {r4(sm['mean_squared_error']['sd'])})."
    )
    lines.append("")
    rows = {r["graph"]: r for r in g["rows"]}
    post = rows[C.POST_HOC_GRAPH]
    lines.append(
        f"**Graph revised after observing outcomes** ({post['label']}; {post['n_edges']} edges, "
        "adds financial to operational): coverage "
        f"{post['interval_coverage']['k']}/{n}, flag recall {post['flag_recall']['k']}/{n}, "
        f"mean squared error {r4(post['mean_squared_error']['value'])}. Not used for any "
        "headline number."
    )
    lines += [
        "",
        "![Coverage per event](results/figures/f2_coverage_per_scenario.svg)",
        "",
        f"*F2. Interval coverage per event with {level}% Wilson intervals; dashed line: nominal "
        f"level {nominal:.2f}.*",
        "",
        "![Predicted vs observed](results/figures/f3_predicted_vs_observed.svg)",
        "",
        "*F3. Point prediction and interval against the author-assigned observed severity; "
        "diamonds mark intervals that miss (points nudged horizontally by kind to reduce "
        "overlap).*",
    ]
    return "\n".join(lines)


def runtime_block() -> str:
    path = C.RESULTS_DIR / "runtime.json"
    if not path.exists():
        return "Expected runtime: PENDING (run `bash reproduce.sh all` once to record it)."
    rt = load("runtime.json")
    minutes = rt["total_seconds"] / 60
    parts = ", ".join(f"{k} {v} s" for k, v in rt["seconds"].items())
    return (
        f"Expected runtime: about {minutes:.0f} minutes for `bash reproduce.sh all` "
        f"(measured: {parts}; Python {rt['python']} on {rt['os']}). Requires Python "
        f"{rt['python'].rsplit('.', 1)[0]} and [uv](https://docs.astral.sh/uv/)."
    )


def limitations_block() -> str:
    h = load("headline.json")
    d = load("support_diagnostic.json")
    t = load("sensitivity.json")
    e9 = load("specificity.json")
    base = {r["name"].split(" (")[0]: r for r in load("baselines.json")["rows"]}["base rate"]
    th = load("model.json")["thresholds"]
    ha = load("hindsight_audit.json")
    n, n_events = h["n_predictions"], h["n_events"]
    kinds = d["by_kind"]
    no_pre = [name.split()[0] for name in ha["events_without_source_dated_before_event"]]
    no_pre_text = (
        ", ".join(no_pre[:-1]) + " and " + no_pre[-1] if len(no_pre) > 1 else "".join(no_pre)
    )
    # Describe how those events' sources relate to the event date, from the computed relations.
    kind_words = {"after": "post-event", "same day": "same-day"}
    relations = [
        kind_words.get(s["relation"], "of uncertain date relative to the event")
        for r in ha["per_event"]
        if not r["has_source_dated_before_event"]
        for s in r["sources"]
    ]
    rel_words = list(dict.fromkeys(relations))
    rel_text = (
        ", ".join(rel_words[:-1]) + " or " + rel_words[-1]
        if len(rel_words) > 1
        else "".join(rel_words)
    )
    if t["curves"]["active_probability_low"]["author_chosen_value"] != th["active_probability_low"]:
        raise SystemExit("sensitivity.json and model.json disagree on a threshold")
    return "\n".join(
        [
            f"- **Undercoverage is structural.** {d['n_outside_support']} of {d['n_failures']} "
            "interval misses lie outside the predictive support. Domain intervals are built on "
            "three state values, so no domain interval can reach an observed severity above the "
            f"highest state value ({kinds['domain']['outside_support']} misses). Cascade "
            "intervals describe a simulated chain probability but are scored against a "
            f"severity ({kinds['cascade']['outside_support']} misses). Widening the nominal "
            "level would not fix either.",
            f"- **Small, clustered sample.** {n} predictions from {n_events} events; "
            "predictions within an event share evidence, random draws and the author's "
            "encoding. All confidence intervals are wide, and the binomial ones are too narrow.",
            "- **Low power.** Target severities cluster tightly (leave-one-event-out mean MSE "
            f"{r4(base['mean_squared_error']['value'])}), so this evaluation has little power to "
            "distinguish forecasters.",
            "- **Hand-specified structure and parameters.** Network structure, conditional "
            "probability tables, state values, graph edges and edge probabilities were set by "
            "the author, not learned from data.",
            "- **Hindsight in the encodings.** Evidence states and outcome severities were "
            "assigned by the author after the events, with knowledge of the outcomes. The "
            "encodings are published in [scenarios/](scenarios/) so they can be inspected.",
            f"- **Hindsight audit of the evidence.** Of {ha['n_facts']} encoded evidence facts, "
            f"{ha['n_knowable']} were judged knowable before the event, "
            f"{ha['n_hindsight_or_uncertain']} were hindsight or uncertain "
            f"({ha['n_hindsight']} hindsight, {ha['n_uncertain']} uncertain); the cited sources "
            f"for {no_pre_text} include none clearly dated before the event (they are "
            f"{rel_text} documents). Judgments are the author's, "
            "recorded per fact in `evidence_audit` in [scenarios/](scenarios/).",
            f"- **Recall only; no negatives.** {e9['n_encoded_negatives']} encoded negatives "
            "and no negative-control events, so specificity and false-positive rate are "
            f"{e9['status']} and flag recall alone cannot separate the model from a rule "
            "that flags everything.",
            f"- **Well-known events, not pre-registered.** The {n_events} events are famous "
            "crises, chosen after the fact; the evaluation protocol was written before this "
            "release's experiments were run, but the model, encodings and thresholds are "
            "older.",
            f"- **Author-chosen thresholds.** Thresholds other than {th['domain_elevated']}, "
            f"{th['composite_margin_per_domain']} and {th['composite_min_band_width']} (the "
            "elevated-domain threshold, the compounding margin and the minimum composite width) "
            "have no documented pre-evaluation record; the active-cascade threshold on the lower "
            f"probability bound, also {th['active_probability_low']}, is among the undocumented "
            "ones. Sensitivity curves: F5 in [results/figures](results/figures/).",
            "- **Post-hoc graph change.** One causal edge (financial to operational) was added "
            "after a miss in the backtest was seen. It is reported separately and excluded from "
            "headline numbers.",
        ]
    )


def method_constants_block() -> str:
    m = load("model.json")
    mc = m["monte_carlo"]
    cw = m["connectivity_weights"]
    th = m["thresholds"]
    rows = [
        ("state values $v(s)$", ", ".join(f"{k} {v}" for k, v in m["state_values"].items())),
        ("confidence level $\\gamma$", m["confidence_level"]),
        (
            "fallback half-widths $\\delta_1, \\delta_2$",
            f"{m['interval_fallback_half_widths']['edge']}, "
            f"{m['interval_fallback_half_widths']['degenerate']}",
        ),
        (
            "combine cut-offs $t_1, t_2$",
            ", ".join(str(x) for x in m["combine_cpd"]["mean_factor_index_cutoffs"]),
        ),
        (
            "combine columns $c_{low}, c_{med}, c_{high}$",
            "; ".join(
                str(m["combine_cpd"][k]) for k in ("column_low", "column_medium", "column_high")
            ),
        ),
        (
            "$P(R \\mid I)$ rows (R = low, medium, high)",
            "; ".join(str(r) for r in m["intermediate_to_risk_cpd_rows"]),
        ),
        ("trials $N$, max hops $D$", f"{mc['n_trials']}, {mc['max_depth']}"),
        ("percentile base $b_{lo}, b_{hi}$", ", ".join(str(x) for x in mc["percentile_base"])),
        ("percentile margin $a, b$", ", ".join(str(x) for x in mc["percentile_margin"])),
        ("percentile clamp $f, g$", ", ".join(str(x) for x in mc["percentile_clamp"])),
        (
            "minimum width $w_0, w_1, \\rho$",
            f"{mc['min_width']['base']}, {mc['min_width']['scale']}, {mc['min_width']['exponent']}",
        ),
        (
            "weights $\\beta_0, \\beta_{out}, \\beta_{in}, \\beta_{act}$",
            f"{cw['base']}, {cw['per_out_edge']}, {cw['per_in_edge']}, {cw['per_active_cascade']}",
        ),
        ("thresholds $\\tau_e, \\tau_c$", f"{th['domain_elevated']}, {th['domain_critical']}"),
        (
            "thresholds $\\tau_p, \\tau_f$",
            f"{th['active_probability_low']}, {th['active_fire_rate']}",
        ),
        (
            "composite $\\kappa$, $W_{min}$",
            f"{th['composite_margin_per_domain']}, {th['composite_min_band_width']}",
        ),
        ("materialized severity $\\tau_y$", th["materialized_severity"]),
    ]
    out = ["| symbol | value |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in rows]
    out.append("")
    out.append("| graph | edges (from, to, $\\pi_{lo}$, $\\pi_{hi}$) |")
    out.append("|---|---|")
    for name, edges in m["graphs"].items():
        listed = "; ".join(f"{e['from']} to {e['to']} [{e['p_low']}, {e['p_high']}]" for e in edges)
        out.append(f"| `{name}` | {listed} |")
    return "\n".join(out)


def datasets_block() -> str:
    lines: list[str] = []
    loaded = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in C.SCENARIO_DIR.glob("*.json")]
    for path, sc in sorted(loaded, key=lambda item: str(item[1]["event_date"])):
        lines += [
            f"### {sc['name']} (`{path.name}`)",
            "",
            f"Event: {sc['event']} ({sc['event_date']}). Evidence encoded for: "
            + ", ".join(sc["evidence"])
            + ". Outcome severities encoded for: "
            + ", ".join(sc["outcome"]["domains"])
            + f"; {len(sc['outcome']['cascades'])} cascade(s); composite.",
            "",
            "| source | publisher | date | URL | status | what was checked |",
            "|---|---|---|---|---|---|",
        ]
        for s in sc["sources"]:
            url = f"<{s['url']}>" if s["url"] else "none"
            lines.append(
                f"| {s['title']} | {s['publisher']} | {s['date']} | {url} | {s['status']} | "
                f"{s['checked_fact']} (checked {s['checked_on']}) |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


BLOCKS = {
    README: {
        "results": results_block,
        "runtime": runtime_block,
        "limitations": limitations_block,
    },
    METHOD: {"constants": method_constants_block},
    DATASETS: {"sources": datasets_block},
}


def render(text: str, name: str, body: str) -> str:
    start, end = f"<!-- generated:{name}:start -->", f"<!-- generated:{name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise SystemExit(f"missing generated block {name!r}")
    replacement = "\n".join((start, body, end))
    return pattern.sub(lambda _: replacement, text)


def main(argv: list[str]) -> int:
    stale = []
    for path, blocks in BLOCKS.items():
        old = path.read_text(encoding="utf-8")
        new = old
        for name, build in blocks.items():
            new = render(new, name, build())
        if new != old:
            stale.append(path.name)
            if "--check" not in argv:
                path.write_text(new, encoding="utf-8", newline="\n")
                print(f"updated {path.relative_to(C.ROOT).as_posix()}")
    if "--check" in argv:
        print("make_tables --check: " + (f"stale: {', '.join(stale)}" if stale else "up to date"))
        return 1 if stale else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
