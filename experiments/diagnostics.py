"""E8 support diagnostic, E9 specificity status and the hindsight audit of the evidence.

Writes results/support_diagnostic.json, results/specificity.json and results/hindsight_audit.json.
"""

from __future__ import annotations

import json
import re
from typing import Any

import common
import config as C
from uncertainty_reasoning.backtest import Prediction
from uncertainty_reasoning.bayes import build_networks
from uncertainty_reasoning.thresholds import DEFAULT_THRESHOLDS

COMMAND = "uv run python experiments/diagnostics.py"


JUDGMENTS = ("yes", "no", "uncertain")
DATE = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2}))?")


def date_relation(text: str | None, event: str) -> str:
    """Relation of every date in a source's date text to the event date.

    "before" only if every date in the text is before the event; "after" only if every date is
    after it; otherwise a description of the mix (same day, same month without a day, ...).
    """
    ey, em, ed = (int(x) for x in event.split("-"))
    rels: list[str] = []
    for y, m, d in DATE.findall(text or ""):
        if d:
            t = (int(y), int(m), int(d))
            rels.append(
                "before" if t < (ey, em, ed) else "same day" if t == (ey, em, ed) else "after"
            )
        elif (int(y), int(m)) != (ey, em):
            rels.append("before" if (int(y), int(m)) < (ey, em) else "after")
        else:
            rels.append("same month, day not given")
    if not rels:
        return "no date"
    unique = list(dict.fromkeys(rels))
    return unique[0] if len(unique) == 1 else " / ".join(unique)


def hindsight_audit() -> dict[str, Any]:
    scenarios = sorted(
        (json.loads(p.read_text(encoding="utf-8")) for p in C.SCENARIO_DIR.glob("*.json")),
        key=lambda sc: str(sc["event_date"]),
    )
    rows = []
    for sc in scenarios:
        judgments = sc["evidence_audit"]["judgments"]
        facts = {(d, f) for d, fs in sc["evidence"].items() for f in fs}
        judged = {(d, f): v for d, fs in judgments.items() for f, v in fs.items()}
        if set(judged) != facts or any(v not in JUDGMENTS for v in judged.values()):
            raise SystemExit(f"{sc['id']}: evidence_audit must judge every evidence fact once")
        sources = [
            {
                "title": s["title"],
                "date": s["date"],
                "relation": date_relation(s["date"], sc["event_date"]),
            }
            for s in sc["sources"]
        ]
        rows.append(
            {
                "event": sc["id"],
                "name": sc["name"],
                "event_date": sc["event_date"],
                "n_facts": len(facts),
                **{f"n_{v}": sum(1 for x in judged.values() if x == v) for v in JUDGMENTS},
                "sources": sources,
                "has_source_dated_before_event": any(s["relation"] == "before" for s in sources),
            }
        )
    totals = {f"n_{v}": sum(r[f"n_{v}"] for r in rows) for v in JUDGMENTS}
    return {
        "experiment": "Hindsight audit of the encoded evidence (author judgments)",
        "command": COMMAND,
        "question": scenarios[0]["evidence_audit"]["question"],
        "n_facts": sum(r["n_facts"] for r in rows),
        "n_knowable": totals["n_yes"],
        "n_hindsight": totals["n_no"],
        "n_uncertain": totals["n_uncertain"],
        "n_hindsight_or_uncertain": totals["n_no"] + totals["n_uncertain"],
        "events_without_source_dated_before_event": [
            r["name"] for r in rows if not r["has_source_dated_before_event"]
        ],
        "per_event": rows,
    }


def outside_support(p: Prediction) -> bool:
    low, high = p.support
    return p.observed < low or p.observed > high


def main() -> None:
    out = common.out_dir(__doc__ or "")
    preds = common.predictions_of(common.backtest(C.HEADLINE_GRAPH, build_networks()))
    failures = [p for p in preds if not common.contains(p)]
    outside = [p for p in failures if outside_support(p)]
    rows = [
        {
            "event": p.scenario_id,
            "kind": p.kind,
            "path": list(p.path),
            "observed": p.observed,
            "interval": [p.predicted_low, p.predicted_high],
            "support": list(p.support),
            "matched": p.matched,
            "outside_support": outside_support(p),
            "side": "above" if p.observed > p.predicted_high else "below",
        }
        for p in failures
    ]
    by_kind = {
        kind: {
            "failures": sum(1 for p in failures if p.kind == kind),
            "outside_support": sum(1 for p in outside if p.kind == kind),
        }
        for kind in common.KINDS
    }
    common.write_json(
        out,
        "support_diagnostic.json",
        {
            "experiment": "E8 support diagnostic for every interval that misses its observation",
            "command": COMMAND,
            "config": common.config_snapshot(),
            "graph": C.HEADLINE_GRAPH,
            "n_predictions": len(preds),
            "n_failures": len(failures),
            "n_outside_support": len(outside),
            "fraction_outside_support": len(outside) / len(failures) if failures else None,
            "n_failures_above_interval": sum(1 for r in rows if r["side"] == "above"),
            "by_kind": by_kind,
            "failures": rows,
        },
    )

    n_negative = sum(1 for p in preds if p.observed < DEFAULT_THRESHOLDS.materialized_severity)
    common.write_json(
        out,
        "specificity.json",
        {
            "experiment": "E9 specificity / false-positive rate",
            "command": COMMAND,
            "status": "PENDING",
            "reason": (
                "Specificity needs encoded negatives (outcomes judged not to materialize). "
                "Every encoded outcome is at or above the materialization threshold, and no "
                "negative-control events are encoded."
            ),
            "n_predictions": len(preds),
            "n_encoded_negatives": n_negative,
            "materialized_threshold": DEFAULT_THRESHOLDS.materialized_severity,
        },
    )
    common.write_json(out, "hindsight_audit.json", hindsight_audit())


if __name__ == "__main__":
    main()
