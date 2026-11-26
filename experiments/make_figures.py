"""Figures F2-F6, drawn only from results/*.json. Writes results/figures/*.svg and *.png.

Style: white background, one accent colour (Okabe-Ito blue) plus greys, light horizontal grid
only, sans-serif 10 pt, no titles (captions live in the README), every interval drawn as an
error bar or band, 6.5 in wide. Distinctions never rely on colour alone (marker or line style).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import config as C  # noqa: E402

ACCENT = "#0072B2"  # Okabe-Ito blue
INK = "#1A1A1A"
DARK = "#4D4D4D"
MID = "#8C8C8C"
LIGHT = "#D9D9D9"
WIDTH_IN = 6.5

EVENT_LABELS = {
    "2008_financial_crisis": "2008 crisis",
    "covid_supply_chain_2020": "COVID-19",
    "solarwinds_breach_2020": "SolarWinds",
    "ftx_collapse_2022": "FTX",
    "svb_liquidity_2023": "SVB",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.edgecolor": DARK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#E8E8E8",
        "grid.linewidth": 0.6,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.hashsalt": "uncertainty-reasoning",
        "svg.fonttype": "path",
    }
)


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((C.RESULTS_DIR / name).read_text(encoding="utf-8"))
    return data


def save(fig: Figure, out: Path, name: str) -> None:
    # Text mode with an explicit LF newline, so the SVG is identical on every OS.
    with (out / f"{name}.svg").open("w", encoding="utf-8", newline="\n") as fh:
        fig.savefig(fh, format="svg", metadata={"Date": None, "Creator": None})
    fig.savefig(out / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote figures/{name}.svg, figures/{name}.png")


def error_from(value: float, low: float, high: float) -> list[list[float]]:
    return [[value - low], [high - value]]


def f2_coverage_per_scenario(out: Path) -> None:
    head = load("headline.json")
    cov = head["interval_coverage"]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0))
    labels = []
    for i, (event, c) in enumerate(cov["per_event"].items()):
        rate = c["k"] / c["n"]
        lo, hi = c["wilson_95"]
        ax.errorbar(
            i,
            rate,
            yerr=error_from(rate, lo, hi),
            fmt="o",
            color=ACCENT,
            ecolor=ACCENT,
            elinewidth=1.2,
            capsize=3,
            markersize=6,
        )
        labels.append(f"{EVENT_LABELS.get(event, event)}\n{c['k']}/{c['n']}")
    i = len(labels)
    lo, hi = cov["wilson_95"]
    ax.errorbar(
        i,
        cov["rate"],
        yerr=error_from(cov["rate"], lo, hi),
        fmt="s",
        color=INK,
        ecolor=INK,
        elinewidth=1.2,
        capsize=3,
        markersize=6,
    )
    labels.append(f"All events\n{cov['k']}/{cov['n']}")
    ax.axhline(cov["nominal"], color=DARK, linestyle="--", linewidth=1.0)
    ax.text(
        i + 1.45,
        cov["nominal"] + 0.015,
        f"nominal {cov['nominal']:.2f}",
        va="bottom",
        ha="right",
        fontsize=9,
        color=DARK,
    )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, i + 1.6)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Interval coverage\n(fraction of predictions)")
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    save(fig, out, "f2_coverage_per_scenario")


DODGE = {"domain": -0.004, "cascade": 0.004, "composite": 0.0}


def f3_predicted_vs_observed(out: Path) -> None:
    preds = load("backtest.json")["predictions"]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.9))
    x_min = 0.6
    ax.plot([x_min, 1], [x_min, 1], color=MID, linestyle=":", linewidth=1.0, zorder=1)
    ax.text(x_min + 0.008, x_min + 0.03, "y = x", color=MID, fontsize=9, ha="left")
    n_in = n_out = 0
    for p in preds:
        inside = p["interval_contains_observed"]
        n_in += inside
        n_out += not inside
        colour = MID if inside else ACCENT
        ax.errorbar(
            p["observed"] + DODGE[p["kind"]],
            p["predicted_mean"],
            yerr=error_from(p["predicted_mean"], p["predicted_low"], p["predicted_high"]),
            fmt="o" if inside else "D",
            color=colour,
            ecolor=colour,
            elinewidth=1.0,
            capsize=2.5,
            markersize=5.5 if inside else 5,
            alpha=0.9,
            zorder=3,
        )
    ax.set_xlim(x_min, 1)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Observed severity (0-1, author-assigned)")
    ax.set_ylabel("Predicted value and interval (0-1)")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=MID,
            linestyle="none",
            markersize=6,
            label=f"interval contains observed ({n_in})",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color=ACCENT,
            linestyle="none",
            markersize=5.5,
            label=f"interval misses observed ({n_out})",
        ),
    ]
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    save(fig, out, "f3_predicted_vs_observed")


def _strip(ax: Axes, values: list[float], seeds: list[int], headline_seed: int) -> None:
    n = len(values)
    for i, (v, s) in enumerate(zip(values, seeds, strict=True)):
        x = (i / (n - 1) - 0.5) * 0.6 if n > 1 else 0.0
        if s == headline_seed:
            continue
        ax.plot(x, v, "o", color=MID, markersize=4.5, alpha=0.8)
    for i, (v, s) in enumerate(zip(values, seeds, strict=True)):
        if s == headline_seed:
            x = (i / (n - 1) - 0.5) * 0.6 if n > 1 else 0.0
            ax.plot(x, v, "D", color=ACCENT, markersize=7, zorder=4)
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([])


def f4_seed_sweep(out: Path) -> None:
    sweep = load("seed_sweep.json")
    rows = sweep["per_seed"]
    seeds = [r["seed"] for r in rows]
    head = sweep["config"]["seed"]
    n = rows[0]["n"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.7))
    panels = (
        ("coverage_k", f"Interval coverage\n(k of {n} predictions)", (0, n)),
        ("flag_recall_k", f"Flag recall\n(k of {n} predictions)", (0, n)),
        ("mean_squared_error", "Mean squared error\n(severity units squared)", None),
    )
    for ax, (key, label, lim) in zip(axes, panels, strict=True):
        _strip(ax, [float(r[key]) for r in rows], seeds, head)
        ax.set_ylabel(label)
        if lim is not None:
            ax.set_ylim(*lim)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=MID,
            linestyle="none",
            markersize=5,
            label=f"other seeds ({len(seeds) - 1})",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color=ACCENT,
            linestyle="none",
            markersize=6,
            label=f"headline seed ({head})",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, out, "f4_seed_sweep")


SENSITIVITY_LABELS = {
    "active_probability_low": "Active-cascade threshold on\nlower probability bound",
    "active_fire_rate": "Active-cascade threshold on\nfire rate (fraction of trials)",
    "domain_elevated": "Elevated-domain threshold\non posterior mean",
}


def f5_threshold_sensitivity(out: Path) -> None:
    curves = load("sensitivity.json")["curves"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.9), sharey=True)
    for ax, (field, curve) in zip(axes, curves.items(), strict=True):
        pts = curve["points"]
        xs = [p["value"] for p in pts]
        for key, colour, style, marker in (
            ("flag_recall", ACCENT, "-", "o"),
            ("coverage", DARK, "--", "s"),
        ):
            ys = [p[f"{key}_rate"] for p in pts]
            lows = [p[f"{key}_wilson_95"][0] for p in pts]
            highs = [p[f"{key}_wilson_95"][1] for p in pts]
            ax.fill_between(xs, lows, highs, color=colour, alpha=0.12, linewidth=0)
            ax.plot(
                xs, ys, linestyle=style, marker=marker, color=colour, markersize=3.5, linewidth=1.4
            )
        chosen = curve["author_chosen_value"]
        ax.axvline(chosen, color=MID, linestyle=":", linewidth=1.0)
        ax.text(chosen, 1.02, "author-chosen", ha="center", va="bottom", fontsize=8, color=DARK)
        ax.set_xlabel(SENSITIVITY_LABELS.get(field, field), fontsize=9)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Rate (95% Wilson band)")
    handles = [
        Line2D([], [], color=ACCENT, linestyle="-", marker="o", markersize=4, label="flag recall"),
        Line2D(
            [], [], color=DARK, linestyle="--", marker="s", markersize=4, label="interval coverage"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    save(fig, out, "f5_threshold_sensitivity")


def f6_support_diagnostic(out: Path) -> None:
    preds = load("backtest.json")["predictions"]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.3))
    x = 0.0
    centres: dict[str, list[float]] = {}
    for p in preds:
        s_lo, s_hi = p["support"]
        ax.vlines(x, s_lo, s_hi, color=LIGHT, linewidth=7, zorder=1)
        ax.plot(
            [x, x], [s_lo, s_hi], linestyle="none", marker="_", color=MID, markersize=7, zorder=1
        )
        ax.vlines(x, p["predicted_low"], p["predicted_high"], color=DARK, linewidth=1.2, zorder=2)
        inside = p["interval_contains_observed"]
        ax.plot(
            x,
            p["observed"],
            "o" if inside else "D",
            color=MID if inside else ACCENT,
            markersize=5.5 if inside else 5.5,
            zorder=3,
        )
        centres.setdefault(p["event"], []).append(x)
        x += 1.0
        nxt = preds.index(p) + 1
        if nxt < len(preds) and preds[nxt]["event"] != p["event"]:
            x += 0.8
    ax.set_xticks(
        [sum(v) / len(v) for v in centres.values()],
        [EVENT_LABELS.get(e, e) for e in centres],
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-0.03, 1.0)
    ax.set_ylabel("Severity / value (0-1)")
    handles = [
        Line2D([], [], color=LIGHT, linewidth=7, label="predictive support"),
        Line2D([], [], color=DARK, linewidth=1.2, label="model interval"),
        Line2D(
            [],
            [],
            marker="o",
            color=MID,
            linestyle="none",
            markersize=5.5,
            label="observed, inside interval",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color=ACCENT,
            linestyle="none",
            markersize=5.5,
            label="observed, outside interval",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=8.5,
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, out, "f6_support_diagnostic")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=C.FIGURES_DIR)
    out: Path = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    f2_coverage_per_scenario(out)
    f3_predicted_vs_observed(out)
    f4_seed_sweep(out)
    f5_threshold_sensitivity(out)
    f6_support_diagnostic(out)


if __name__ == "__main__":
    main()
