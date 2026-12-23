"""Landmark forecasts and the exploratory crossing hazard (round 4, WP4).

    .venv/r2/Scripts/python.exe scripts/r4_horizons.py --local   # fit, score and write
    .venv/r2/Scripts/python.exe scripts/r4_horizons.py --check   # replay, compare byte for byte

Settings are frozen in experiments/r4/horizons_config.json. Only the development archive is
read. ``--local`` writes experiments/r4/horizons.json, ml/artifacts/r4/horizons/ and
docs/R4_HORIZONS.md; ``--check`` rebuilds all of them in memory and writes nothing.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

# One thread keeps the floating point sums, and so the output bytes, the same between runs.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import numpy as np  # noqa: E402
import r4_data  # noqa: E402
import r4_hazard as H  # noqa: E402
import r4_landmarks as L  # noqa: E402
import r4_metrics as M  # noqa: E402
import r4_protocol as P  # noqa: E402

RESULTS = "experiments/r4/horizons.json"
PREDICTIONS = "ml/artifacts/r4/horizons/predictions.npz"
HAZARD_PREDICTIONS = "ml/artifacts/r4/horizons/hazard_predictions.npz"
REPORT = "docs/R4_HORIZONS.md"
# --check refits every landmark model from the development archive, so it cannot run offline.
R4_PACKAGE = {"check_needs_raw": True}
SOURCES = (
    "ml/src/r4_protocol.py",
    "ml/src/r4_metrics.py",
    "ml/src/r4_data.py",
    "ml/src/r4_cascade.py",
    "ml/src/r4_history.py",
    "ml/src/r4_sequence.py",
    "ml/src/r4_landmarks.py",
    "ml/src/r4_hazard.py",
    "scripts/r4_horizons.py",
)
NAMES = {
    "persistence": "Persistence",
    "tuned_cascade": "Tuned cascade",
    "compact_history": "Compact history",
    "ordered_history": "Ordered history",
}


STARTED = time.monotonic()


def log(message):
    print(f"[{time.monotonic() - STARTED:6.0f} s] {message}", file=sys.stderr, flush=True)


def text_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def npz_bytes(arrays: dict) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def rounded(value):
    """Eight decimals, so that the file does not carry rounding noise as if it were signal."""
    if isinstance(value, dict):
        return {str(k): rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8) + 0.0 if np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def analyse(frame, config, procedures=None):
    """The whole study on one development message table. Returns (results, arrays, hazard)."""
    hours = sorted(config["landmarks_hours"], reverse=True)
    populations = L.landmark_populations(frame, hours)
    folds = L.cohort_folds(populations)
    procedures = L.candidates(config) if procedures is None else procedures

    landmarks = {}
    for h in hours:
        log(f"landmark {h} h: {len(populations[h])} events")
        landmarks[h] = L.run_landmark(h, populations[h], folds, procedures)
    common = populations[hours[0]].event_ids

    results = {"landmarks": {}, "pairs": {}, "hazard": {"landmarks": {}}}
    by_event = H.streams(frame)
    hazard_arrays = {}
    for i, h in enumerate(hours):
        log(f"scoring {h} h")
        item = landmarks[h]
        everyone = np.ones(item.event_id.size, bool)
        counts = {
            "eligible_events": int(item.event_id.size),
            "positives": int(M.is_high(item.y).sum()),
            "latest_report_high": int(M.is_high(item.latest_risk).sum()),
            "mean_reports_seen": float(item.n_messages.mean()),
            "latest_target_time_to_tca_days": float(item.target_time_to_tca.max()),
        }
        if i:
            previous = landmarks[hours[i - 1]]
            both = previous.event_id
            new = L.received_new(previous, item, both)
            counts["newly_eligible_events"] = int(item.event_id.size - both.size)
            counts["with_new_report_since_previous_landmark"] = int(new.sum())
        data = H.risk_set(populations[h], by_event, config["hazard"]["bin_days"])
        counts["crossing"] = H.crossing_counts(data)
        results["landmarks"][h] = {
            "counts": counts,
            "selected": item.selected,
            "horizon_cohort": L.landmark_report(item, everyone, config),
            "common_cohort": L.landmark_report(item, item.rows(common), config),
        }

    for a, b in zip(hours[:-1], hours[1:], strict=True):
        log(f"waiting from {a} h to {b} h")
        earlier, later = landmarks[a], landmarks[b]
        results["pairs"][f"{a}_to_{b}"] = {
            "common_cohort": L.pair_report(earlier, later, common, config, sensitivity=True),
            "pair_cohort": L.pair_report(earlier, later, earlier.event_id, config),
            "composition": L.composition_report(earlier, later, common, config),
        }

    for h in hours:
        log(f"hazard {h} h")
        report, arrays = H.analyse(populations[h], by_event, folds, config)
        results["hazard"]["landmarks"][h] = report
        if arrays is not None:
            hazard_arrays.update({f"h{h}_{k}": v for k, v in arrays.items()})
    feasible = [h for h in hours if results["hazard"]["landmarks"][h]["feasibility"]["feasible"]]
    results["hazard"]["feasible_landmarks_hours"] = feasible
    results["hazard"]["infeasible_landmarks_hours"] = [h for h in hours if h not in feasible]
    results["hazard"]["physical_crossing_time"] = (
        "infeasible: risk is seen only at reports, reports are irregular, none follows the final "
        "message and reported risk crosses -6 in both directions"
    )

    arrays = {}
    for h in hours:
        item = landmarks[h]
        for key in ("event_id", "fold", "y", "latest_risk", "n_messages"):
            arrays[f"h{h}_{key}"] = getattr(item, key)
        for name in item.forecast:
            arrays[f"h{h}_{name}_forecast"] = item.forecast[name]
            arrays[f"h{h}_{name}_ranking"] = item.ranking[name]
    return results, arrays, hazard_arrays


# Report.


def number(value, digits=3):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else str(value)


def with_ci(result, digits=3, signed=False):
    sign = "+" if signed else ""
    estimate = result["estimate"]
    ci = result["ci"]

    def text(v):
        return f"{v:{sign}.{digits}f}" if isinstance(v, (int, float)) else str(v)

    return f"{text(estimate)} [{text(ci[0])}, {text(ci[1])}]" if ci else f"{text(estimate)} [n/a]"


def count_ci(result):
    return with_ci(result, digits=0, signed=True)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def hours_list(hours):
    return ", ".join(f"{h} h" for h in hours) if hours else "none"


def summary_lines(results) -> str:
    """The verdicts, read off the recorded intervals."""
    marks, pairs = results["landmarks"], results["pairs"]
    hazard = results["hazard"]["landmarks"]
    hours = list(marks)
    out = ["## Verdicts (common cohort, exploratory)\n"]
    out.append("Waiting for the next landmark, pooled ESA loss:\n")
    for key, pair in pairs.items():
        verdicts = {
            name: pair["common_cohort"]["procedures"][name]["all"]["loss_verdict"] for name in NAMES
        }
        parts = [
            f"{label} for {', '.join(NAMES[n].lower() for n, v in verdicts.items() if v == value)}"
            for value, label in (
                ("lower", "lower"),
                ("higher", "higher"),
                ("no demonstrated change", "no demonstrated change"),
            )
            if value in verdicts.values()
        ]
        out.append(f"- {key.replace('_to_', ' to ')} h: {'; '.join(parts)}.")
    out.append("\nProcedures against each other at the same landmark, pooled ESA loss:\n")
    for challenger, comparator in results["config"]["contrasts"]:
        key = f"{challenger}_minus_{comparator}"
        verdicts = {h: marks[h]["common_cohort"]["contrasts"][key]["loss_verdict"] for h in hours}
        lower = [h for h in hours if verdicts[h] == "lower"]
        higher = [h for h in hours if verdicts[h] == "higher"]
        out.append(
            f"- {NAMES[challenger]} - {NAMES[comparator].lower()}: lower at {hours_list(lower)}; "
            f"higher at {hours_list(higher)}; otherwise no demonstrated change."
        )
    found = [
        f"{NAMES[challenger].lower()} at {h} h ({cohort.split('_')[0]} cohort)"
        for h in hours
        for cohort in ("common_cohort", "horizon_cohort")
        for challenger, comparator in results["config"]["contrasts"]
        if comparator == "persistence"
        and marks[h][cohort]["contrasts"][f"{challenger}_minus_{comparator}"]["found_at_budget"][
            "ci"
        ][0]
        > 0
    ]
    out.append(
        "\nHigh-risk events found at the 5% budget, against latest-risk ranking: "
        + (
            "the interval lies above zero for " + ", ".join(found) + "."
            if found
            else "no interval lies above zero at any landmark, in either cohort."
        )
    )
    feasible = [h for h in hours if hazard[h]["feasibility"]["feasible"]]
    out.append(
        f"\nHazard of a first reported crossing: feasible at {hours_list(feasible)}, infeasible "
        f"at {hours_list([h for h in hours if h not in feasible])} (reasons below). Crossing time "
        "of the underlying risk: infeasible at every landmark."
    )
    for h in feasible:
        e = hazard[h]["evaluation"]
        out.append(
            f"- {h} h: Brier against the base rate "
            f"{with_ci(e['brier']['hazard_minus_base_rate'], 5, signed=True)}, against the "
            f"latest-risk model {with_ci(e['brier']['hazard_minus_latest_risk'], 5, signed=True)}; "
            f"AUC against the latest-risk model "
            f"{with_ci(e['auc']['hazard_minus_latest_risk'], signed=True)}."
        )
    return "\n".join(out) + "\n"


def render_report(results) -> str:
    marks = results["landmarks"]
    hours = list(marks)
    pairs = results["pairs"]
    hazard = results["hazard"]["landmarks"]
    boot = results["config"]["bootstrap"]["draws"]
    out = [
        "# Round 4: landmark forecasts before closest approach (WP4)\n",
        "Generated by `scripts/r4_horizons.py` from `experiments/r4/horizons.json`; do not edit "
        "numbers by hand. Settings: `experiments/r4/horizons_config.json`, frozen before the run "
        "(descriptive counts had been read, no model had been fitted). Amendment: "
        + results["config"]["amendment"]
        + "\n",
        "**Scope.** Retrospective and exploratory, on the development archive only, which earlier "
        "rounds already examined. Official test histories stop at 48 h, so there is no transfer "
        "check below that. The quantities are reported `risk` values: nothing here is a statement "
        "about physical collision hazard, and a difference between landmarks is not a causal "
        "effect of delaying a decision. Waiting also leaves less time to act, which is not "
        f"scored. Intervals are 95% paired event bootstraps ({boot} draws, strata outer block "
        "by outcome, fits held fixed, no refit variation, no multiplicity adjustment).\n",
        "After the first complete run, the held-out check of the observation model, the "
        "verdict summary and report wording were added; no forecast, grid or decision rule "
        "changed.\n",
        summary_lines(results),
        "## Counts\n",
    ]
    rows = []
    for h in hours:
        c = marks[h]["counts"]
        x = c["crossing"]
        rows.append(
            [
                f"{h} h",
                c["eligible_events"],
                c["positives"],
                c.get("newly_eligible_events", "-"),
                c.get("with_new_report_since_previous_landmark", "-"),
                number(c["mean_reports_seen"], 2),
                x["below_threshold_at_landmark"],
                x["later_reported_crossing"],
                x["crossed_and_final_high"],
                x["crossed_then_final_below"],
            ]
        )
    out.append(
        table(
            [
                "Landmark",
                "Eligible",
                "Positives",
                "Newly eligible",
                "Got a new CDM since previous",
                "Mean CDMs seen",
                "Latest below -6",
                "Later reported crossing",
                "Crossed, ends high",
                "Crossed, ends below",
            ],
            rows,
        )
    )
    common = marks[hours[0]]["common_cohort"]
    out.append(
        f"The common cohort is the {common['events']} events ({common['positives']} positives) "
        "eligible at the earliest landmark. Outer folds are those of the whole cohort, so an "
        "event keeps its fold at every landmark. Every target was reported after its landmark "
        "(checked in the run).\n"
    )
    for cohort, title in (
        ("common_cohort", "Common cohort (same events at every landmark)"),
        ("horizon_cohort", "Horizon-specific cohort (all eligible events)"),
    ):
        out.append(f"## {title}\n")
        rows = []
        for h in hours:
            for name, label in NAMES.items():
                s = marks[h][cohort]["procedures"][name]
                rows.append(
                    [
                        f"{h} h",
                        label,
                        with_ci(s["esa_loss"]),
                        f"{s['tp']}/{s['positives']}",
                        s["fp"],
                        s["calls"],
                        number(s["found_at_budget"], 1),
                        s["reviewed_at_budget"],
                    ]
                )
        out.append(
            table(
                [
                    "Landmark",
                    "Procedure",
                    "ESA loss",
                    "Detected",
                    "False calls",
                    "Called high",
                    "Found at 5% budget",
                    "Reviewed",
                ],
                rows,
            )
        )
    out.append("## Procedures against each other at each landmark (common cohort)\n")
    rows = []
    for h in hours:
        for challenger, comparator in results["config"]["contrasts"]:
            label = f"{NAMES[challenger]} - {NAMES[comparator].lower()}"
            c = marks[h]["common_cohort"]["contrasts"][f"{challenger}_minus_{comparator}"]
            rows.append(
                [
                    f"{h} h",
                    label,
                    with_ci(c["esa_loss"], signed=True),
                    c["loss_verdict"],
                    count_ci(c["tp"]),
                    count_ci(c["fp"]),
                    with_ci(c["found_at_budget"], 1, signed=True),
                ]
            )
    out.append(
        table(
            [
                "Landmark",
                "Contrast",
                "ESA loss difference",
                "Loss verdict",
                "Detected",
                "False calls",
                "Found at 5% budget",
            ],
            rows,
        )
    )
    out.append(
        "## What waiting for the next landmark changes (common cohort)\n\n"
        "Later minus earlier landmark, same events. A negative loss change is better.\n"
    )
    rows = []
    for key, pair in pairs.items():
        item = pair["common_cohort"]
        for name, label in NAMES.items():
            c = item["procedures"][name]["all"]
            rows.append(
                [
                    key.replace("_to_", " to ") + " h",
                    label,
                    with_ci(c["esa_loss"], signed=True),
                    c["loss_verdict"],
                    count_ci(c["tp"]),
                    count_ci(c["fp"]),
                    count_ci(c["calls"]),
                    with_ci(c["found_at_budget"], 1, signed=True),
                ]
            )
    out.append(
        table(
            [
                "Wait",
                "Procedure",
                "ESA loss change",
                "Verdict",
                "Detected",
                "False calls",
                "Called high (review burden)",
                "Found at 5% budget",
            ],
            rows,
        )
    )
    out.append(
        "## Events with and without a new CDM (common cohort)\n\n"
        "Without a new report the messages are unchanged, so persistence cannot change there; "
        "any change of another procedure comes from refitting and reselecting at the later "
        "landmark and from features measured relative to it (the age of the last message). "
        "Losses of small subgroups rest on very few positives. `inf` means no true positive and "
        "`nan` no positive at all, so the loss is undefined.\n"
    )
    rows = []
    for key, pair in pairs.items():
        item = pair["common_cohort"]
        for group, short in (("with_new_report", "new CDM"), ("without_new_report", "no new CDM")):
            size = item[group]
            for name, label in NAMES.items():
                c = item["procedures"][name][group]
                if c is None:
                    continue
                s = c["switches"]
                rows.append(
                    [
                        key.replace("_to_", " to ") + " h",
                        f"{short} ({size['events']}, {size['positives']} pos.)",
                        label,
                        f"{number(c['before']['esa_loss'])} -> {number(c['after']['esa_loss'])}",
                        f"{c['before']['tp']} -> {c['after']['tp']}",
                        f"+{s['positives_gained']} / -{s['positives_lost']}",
                        f"{c['before']['fp']} -> {c['after']['fp']}",
                        f"+{s['false_calls_added']} / -{s['false_calls_removed']}",
                        " -> ".join(number(v, 1) for v in c["budget_reviews"]),
                        " -> ".join(number(v, 1) for v in c["budget_found"]),
                    ]
                )
    out.append(
        table(
            [
                "Wait",
                "Group",
                "Procedure",
                "ESA loss",
                "Detected",
                "Positives gained / lost",
                "False calls",
                "False calls added / removed",
                "Budget reviews spent here",
                "Positives found in budget",
            ],
            rows,
        )
    )
    out.append(
        "## New information against cohort composition\n\n"
        "Change in horizon-specific loss = change on the common cohort (same events: new CDMs and "
        "refitting) + a remainder: how differently the two landmarks' own cohorts behave from the "
        "common one. Where no event is added it comes from the events outside the common cohort. "
        "This is an accounting identity, not a causal decomposition.\n"
    )
    rows = []
    for key, pair in pairs.items():
        item = pair["composition"]
        for name, label in NAMES.items():
            d = item["procedures"][name]
            rows.append(
                [
                    key.replace("_to_", " to ") + " h",
                    f"+{item['events_added']} ({item['positives_added']} pos.)",
                    label,
                    with_ci(d["total"], signed=True),
                    with_ci(d["same_events"], signed=True),
                    with_ci(d["cohort_composition"], signed=True),
                ]
            )
    out.append(
        table(["Wait", "Events added", "Procedure", "Total", "Same events", "Composition"], rows)
    )
    out.append(
        "## Exploratory hazard of a first reported crossing\n\n"
        "Outcome: the first later report at or above -6, among events whose latest report is "
        "below it. It is a property of the report stream, not the final status: the counts table "
        "shows how many crossers end below -6 again. A bin without a report says nothing about "
        "the risk in it. The time of a physical or latent crossing is **infeasible** to infer "
        "from this archive: risk is seen only at irregular reports, none follows the final "
        "message and reported risk moves in both directions.\n"
    )
    rows = []
    for h in hours:
        f = hazard[h]["feasibility"]
        rows.append(
            [
                f"{h} h",
                f["crossings"],
                min(f["training_crossings_by_fold"]),
                f"{f['share_localised_within_one_bin']:.1%}",
                number(f["median_gap_days"], 2),
                "feasible" if f["feasible"] else "infeasible: " + "; ".join(f["reasons"]),
            ]
        )
    out.append(
        table(
            [
                "Landmark",
                "Crossings",
                "Fewest training crossings",
                "Localised within one bin",
                "Median gap (days)",
                "Verdict",
            ],
            rows,
        )
    )
    done = [h for h in hours if "evaluation" in hazard[h]]
    if done:
        rows = []
        for h in done:
            e = hazard[h]["evaluation"]
            rows.append(
                [
                    f"{h} h",
                    f"{e['crossings']}/{e['events']}",
                    number(e["expected_crossings"], 1),
                    number(e["brier"]["hazard"]["estimate"], 5),
                    with_ci(e["brier"]["hazard_minus_base_rate"], 5, signed=True),
                    with_ci(e["brier"]["hazard_minus_latest_risk"], 5, signed=True),
                    with_ci(e["auc"]["hazard"]),
                    with_ci(e["auc"]["hazard_minus_latest_risk"], signed=True),
                ]
            )
        out.append(
            table(
                [
                    "Landmark",
                    "Observed crossings",
                    "Expected",
                    "Brier",
                    "Brier - base rate",
                    "Brier - latest-risk model",
                    "AUC",
                    "AUC - latest-risk model",
                ],
                rows,
            )
        )
        rows = []
        for h in done:
            r = hazard[h]["evaluation"]["report_in_bin"]
            rows.append(
                [
                    f"{h} h",
                    r["rows"],
                    number(r["brier_model"], 5),
                    number(r["brier_bin_rate"], 5),
                    with_ci(r["model_minus_bin_rate"], 5, signed=True),
                ]
            )
        out.append("Observation model (is there a report in the bin), held out:\n")
        out.append(
            table(
                ["Landmark", "Event bins", "Brier", "Brier of bin rate", "Difference"],
                rows,
            )
        )
        out.append(
            "Observation opportunities and first crossings by 12 h bin (outer test). Pooled "
            "expected counts track observed ones almost by construction with equal folds, so "
            "they are not a calibration check; the Brier comparisons are.\n"
        )
        rows = []
        for h in done:
            for b in hazard[h]["evaluation"]["bins"]:
                rows.append(
                    [
                        f"{h} h",
                        number(b["midpoint_hours"], 0),
                        b["events_not_yet_crossed"],
                        b["with_a_report"],
                        number(b["expected_with_a_report"], 0),
                        b["first_crossings"],
                        number(b["expected_first_crossings"], 1),
                    ]
                )
        out.append(
            table(
                [
                    "Landmark",
                    "Bin midpoint (h before TCA)",
                    "Not yet crossed",
                    "With a report",
                    "Expected",
                    "First crossings",
                    "Expected",
                ],
                rows,
            )
        )
    out.append(
        "## Limits\n\n"
        "- Positives are few (52 to 66), and several intervals are wide. No demonstrated change "
        "is not evidence of equivalence.\n"
        "- The cohort requires a report at least 48 h before closest approach and one below 24 h, "
        "as in the challenge. Events first reported after 48 h are absent at 36 h and 24 h, and "
        "membership depends on a later report existing.\n"
        "- The tuned cascade (WP2) and the ordered-history model (WP3) are refitted at each "
        "landmark with grids written for the 48 h horizon; the compact model belongs to this "
        "work package. All landmark contrasts are exploratory and none is a test of H1 to H3.\n"
        "- The hazard model holds the state at the landmark fixed and uses one regularisation "
        "setting; it is a description of the report stream, not an alerting tool.\n\n"
        "## Reproduce\n\n"
        "```\n"
        ".venv/r2/Scripts/python.exe scripts/r4_horizons.py --local\n"
        ".venv/r2/Scripts/python.exe scripts/r4_horizons.py --check\n"
        ".venv/Scripts/python -m pytest ml/tests/test_r4_landmarks.py ml/tests/test_r4_hazard.py\n"
        "```\n"
    )
    return "\n".join(out)


def build(raw_dir: Path) -> dict[str, bytes]:
    """Every output file as bytes, keyed by its path below the repository root."""
    config = L.load_config()
    frame = L.load_frame(raw_dir)
    results, arrays, hazard_arrays = analyse(frame, config)
    predictions, hazard_predictions = npz_bytes(arrays), npz_bytes(hazard_arrays)
    head = {
        "schema": 1,
        "status": config["status"],
        "config": config,
        "config_sha256": P.content_digest(config),
        "imported_config_sha256": {
            name: P.content_digest(json.loads((ROOT / item["config"]).read_text("utf-8")))
            for name, item in config["imported"].items()
            if name != "note"
        },
        "protocol_sha256": P.content_digest(P.load_protocol()),
        "source_sha256": {name: text_sha256(ROOT / name) for name in SOURCES},
        "raw_sha256": {"train_data.zip": r4_data.raw_provenance(raw_dir)["train_data.zip"]},
        "array_sha256": {
            PREDICTIONS: hashlib.sha256(predictions).hexdigest(),
            HAZARD_PREDICTIONS: hashlib.sha256(hazard_predictions).hexdigest(),
        },
    }
    document = M.json_safe(rounded(head | results))
    text = json.dumps(document, sort_keys=True, indent=1, allow_nan=False) + "\n"
    # Render from the parsed file, so the report is a function of the recorded numbers.
    parsed = json.loads(text)
    for key in ("landmarks", "pairs"):
        parsed[key] = dict(sorted(parsed[key].items(), key=lambda kv: -int(kv[0].split("_")[0])))
    return {
        RESULTS: text.encode(),
        PREDICTIONS: predictions,
        HAZARD_PREDICTIONS: hazard_predictions,
        REPORT: render_report(parsed).encode(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true", help="fit, score and write the outputs")
    mode.add_argument("--check", action="store_true", help="replay and compare byte for byte")
    parser.add_argument("--raw-dir", type=Path, default=r4_data.RAW_DIR)
    parser.add_argument("--root", type=Path, default=ROOT, help="where outputs live")
    args = parser.parse_args(argv)
    outputs = build(args.raw_dir)
    failed = []
    for name, content in outputs.items():
        path = args.root / name
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                failed.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"{hashlib.sha256(content).hexdigest()}  {name}")
    if failed:
        raise SystemExit(f"r4_horizons: FAILED: differs from a replay: {', '.join(failed)}")
    print("checked" if args.check else "wrote")


if __name__ == "__main__":
    main()
