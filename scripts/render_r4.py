"""Render the round 4 macros, tables, figures and results record from the frozen reports.

Nothing is fitted or resampled. Every number comes from ``experiments/r4/*.json``; the
latest-versus-final figure also reads two saved arrays (the latest risk of every development
event, and its final risk). Outputs:

* ``paper/r4_results.tex``: the ``Four*`` macros and tables used by the three paper documents;
* ``paper/figures/r4/*.png`` and ``figure_data.json``: four figures and the values they plot;
* ``docs/R4_RESULTS.md``: the same numbers with the report and key each one comes from.

``--check`` renders in memory and compares the text outputs (line endings ignored). Figures are
checked by the digest of their data, stored in each PNG, so another font renderer does not fail
the check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT_NAMES = (
    "cascade",
    "history",
    "inference",
    "influence",
    "shift",
    "utility",
    "horizons",
)
CASCADE_ARRAYS = "ml/artifacts/r4/cascade/development.npz"
LABEL_ARRAYS = "ml/artifacts/r4/inference/labels.npz"
TEX = ROOT / "paper/r4_results.tex"
FIGURES = ROOT / "paper/figures/r4"
DOC = ROOT / "docs/R4_RESULTS.md"
DATA_NAME = "figure_data.json"
FIGURE_NAMES = ("latest_vs_final", "loss_decomposition", "detection_curves", "landmarks")
THRESHOLD = -6.0

CASCADES = (
    ("persistence", "Persistence (identity)"),
    ("offset_shift", "Offset"),
    ("threshold_promotion", "Narrow promotion family"),
    ("staircase", "Staircase"),
    ("contextual_cascade", "Contextual cascade"),
    ("tuned_cascade", "Tuned cascade (H1)"),
)
FAMILIES = (
    ("persistence", "Latest risk, unchanged"),
    ("tuned_cascade", "Tuned cascade"),
    ("latest_risk_model", "Latest-risk model"),
    ("snapshot_model", "Latest message (snapshot)"),
    ("unordered_history", "Order-free history"),
    ("ordered_history", "Ordered history"),
    ("sequence_model", "Sequence encoder"),
    ("cadence_only", "Cadence only"),
    ("latest_cadence", "Latest risk and cadence"),
)
LANDMARK_PROCEDURES = (
    ("persistence", "Persistence", "#000000", "o", "-"),
    ("tuned_cascade", "Tuned cascade", "#E69F00", "s", "--"),
    ("compact_history", "Compact history", "#56B4E9", "^", "-."),
    ("ordered_history", "Ordered history", "#0072B2", "D", ":"),
)
BUDGETS = ("0.01", "0.05", "0.1", "0.2")
RANKINGS = (
    ("latest_risk", "Latest risk", "#000000", "o", "-"),
    ("cascade", "Tuned cascade", "#E69F00", "s", "--"),
    ("history", "History ranking", "#0072B2", "D", "-."),
)


# --------------------------------------------------------------------------- inputs


def load_reports(root: Path = ROOT) -> dict:
    return {
        name: json.loads((root / f"experiments/r4/{name}.json").read_bytes())
        for name in REPORT_NAMES
    }


def array_digest(array: np.ndarray) -> str:
    header = f"{array.dtype.str}{array.shape}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def load_development(root: Path = ROOT) -> dict:
    """Latest and final risk of every development event, joined on the event ID."""
    with np.load(root / CASCADE_ARRAYS, allow_pickle=False) as data:
        ids = data["event_id"]
        row = [str(name) for name in data["procedures"]].index("persistence")
        latest = data["raw"][row]
        folds = data["fold_config"]
        names = [str(name) for name in data["procedures"]]
    with np.load(root / LABEL_ARRAYS, allow_pickle=False) as data:
        label_ids, final = data["development_event_id"], data["development_final_risk"]
    if len(np.unique(ids)) != len(ids) or len(np.unique(label_ids)) != len(label_ids):
        raise ValueError("duplicate event ID in the saved arrays")
    order, label_order = np.argsort(ids), np.argsort(label_ids)
    if not np.array_equal(ids[order], label_ids[label_order]):
        raise ValueError("cascade and label arrays cover different events")
    return {
        "event_id": ids[order],
        "latest": latest[order],
        "final": final[label_order],
        "fold_rules": [str(rule) for rule in folds[names.index("tuned_cascade")]],
    }


def parse_rule(rule: str) -> dict:
    """Band width, promoted value and cap of a selected cascade rule."""
    width = re.search(r"\bw=([0-9.]+)", rule)
    value = re.search(r"\bv=(-[0-9.]+)", rule)
    cap = re.search(r"\bcap=(-[0-9.]+)", rule)
    return {
        "rule": rule,
        "width": float(width[1]) if width else 0.0,
        "value": float(value[1]) if value else None,
        "cap": float(cap[1]) if cap else None,
        "veto_miss_km": 20 if "miss>20000" in rule else None,
    }


def claim_counts(inference: dict) -> Counter:
    return Counter(claim["status"] for claim in inference["claims"])


# --------------------------------------------------------------------------- figure data


def figure_data(reports: dict, development: dict) -> dict:
    cascade, utility = reports["cascade"], reports["utility"]
    latest, final, ids = development["latest"], development["final"], development["event_id"]
    high, alerted = final >= THRESHOLD, latest >= THRESHOLD
    rules = [parse_rule(rule) for rule in development["fold_rules"]]
    selected = cascade["development"]["procedures"]["tuned_cascade"]["selected_by_fit"]
    if [rule["rule"] for rule in rules] != selected:
        raise ValueError("saved fold rules differ from the cascade report")
    official = cascade["official"]["procedures"]["tuned_cascade"]["selected_by_fit"][0]
    pivot = reports["influence"]["contrasts"]["H1"]["leave_one_positive_out"]
    (event,) = pivot["events_that_end_the_sign"]
    (row,) = np.flatnonzero(ids == event)
    counts = {
        "events": int(len(ids)),
        "high": int(high.sum()),
        "alerted": int(alerted.sum()),
        "alerted_high": int((alerted & high).sum()),
        "missed_high": int((~alerted & high).sum()),
        "latest_below_axis": int((latest < -10).sum()),
        "final_below_axis": int((final < -10).sum()),
    }
    rule_report = utility["populations"]["development"]["queues"]["latest_risk_alert_rule"]
    if (counts["alerted"], counts["alerted_high"], counts["missed_high"]) != (
        rule_report["alerts"],
        rule_report["found"],
        rule_report["missed"],
    ):
        raise ValueError("alert counts differ from the utility report")

    decomposition = {}
    for population in ("development", "official"):
        rows = {}
        for name, _ in CASCADES[1:]:
            entry = cascade[population]["procedures"][name]
            interval = entry["contrast_vs_persistence"]["stratified"]["ci"]
            rows[name] = {**entry["decomposition"]["delta"], "total_ci": interval}
        decomposition[population] = rows

    detection = {}
    for population in ("development", "official"):
        entry = utility["populations"][population]
        budgets = entry["queues"]["all_events"]["budgets"]
        detection[population] = {
            "positives": entry["positives"],
            "reviewed": [budgets[b]["reviewed"] for b in BUDGETS],
            "rankings": {
                name: {
                    "found": [budgets[b]["rankings"][name]["found"] for b in BUDGETS],
                    "ci": [budgets[b]["rankings"][name]["found_ci"] for b in BUDGETS],
                }
                for name, *_ in RANKINGS
            },
        }

    horizons = reports["horizons"]["landmarks"]
    hours = sorted((int(h) for h in horizons), reverse=True)
    landmarks = {
        "hours": hours,
        "events": horizons[str(hours[0])]["common_cohort"]["events"],
        "positives": horizons[str(hours[0])]["common_cohort"]["positives"],
        "procedures": {},
    }
    for name, *_ in LANDMARK_PROCEDURES:
        entries = [horizons[str(h)]["common_cohort"]["procedures"][name] for h in hours]
        landmarks["procedures"][name] = {
            "loss": [e["esa_loss"]["estimate"] for e in entries],
            "loss_ci": [e["esa_loss"]["ci"] for e in entries],
            "found": [e["found_at_budget"] for e in entries],
            "reviewed": [e["reviewed_at_budget"] for e in entries],
        }

    return {
        "latest_vs_final": {
            "arrays_sha256": {
                "event_id": array_digest(ids),
                "latest": array_digest(latest),
                "final": array_digest(final),
            },
            "fold_rules": rules,
            "official_rule": parse_rule(official),
            "pivot_event": {
                "event_id": int(event),
                "latest": float(latest[row]),
                "final": float(final[row]),
                "delta_without": pivot["min"],
            },
            "counts": counts,
        },
        "loss_decomposition": decomposition,
        "detection_curves": detection,
        "landmarks": landmarks,
    }


def data_digest(section: dict) -> str:
    text = json.dumps(section, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def data_text(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


# --------------------------------------------------------------------------- figures

STYLE = {
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def save(figure, path: Path, section: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        dpi=300,
        metadata={"Source": data_digest(section), "Software": None},
    )
    plt.close(figure)


def draw_latest_vs_final(path: Path, section: dict, development: dict) -> None:
    latest = np.clip(development["latest"], -10, None)
    final = np.clip(development["final"], -10, None)
    high = development["final"] >= THRESHOLD
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), layout="constrained")
    widest = max(rule["width"] for rule in section["fold_rules"])
    for axis, limits, title in zip(
        axes,
        ((-10.3, -1.8), (-6.8, -5.4)),
        ("(a) All events (below $-10$ drawn at $-10$)", "(b) Promotion bands"),
        strict=True,
    ):
        axis.axvspan(THRESHOLD - widest, THRESHOLD, color="#E69F00", alpha=0.15, lw=0)
        axis.scatter(latest[~high], final[~high], s=5, c="#999999", alpha=0.35, lw=0)
        axis.scatter(latest[high], final[high], s=14, c="#0072B2", marker="D", lw=0)
        axis.axhline(THRESHOLD, color="#000000", lw=0.8)
        axis.axvline(THRESHOLD, color="#000000", lw=0.8)
        axis.set_xlim(*limits)
        axis.set_title(title)
        axis.set_xlabel("latest risk at the 48 h cutoff")
    axes[0].set_ylim(-10.3, -1.8)
    axes[1].set_ylim(-10.3, -1.8)
    axes[0].set_ylabel("final reported risk")
    for width, style in zip(
        sorted({rule["width"] for rule in section["fold_rules"]} - {0.0}),
        (":", "--", "-"),
        strict=False,
    ):
        axes[1].axvline(
            THRESHOLD - width,
            color="#D55E00",
            lw=0.9,
            ls=style,
            label=f"${THRESHOLD - width:g}$",
        )
    axes[1].legend(title="band lower edge", loc="lower left", title_fontsize=7)
    for cap in sorted({r["cap"] for r in section["fold_rules"] if r["cap"] is not None}):
        axes[0].axvline(cap, color="#D55E00", lw=0.9, ls="--")
        axes[0].annotate(
            f"cap ${cap:g}$ (one fold)",
            (cap, -8.6),
            textcoords="offset points",
            xytext=(3, 0),
            rotation=90,
            fontsize=7,
        )
    pivot = section["pivot_event"]
    axes[0].scatter(
        [pivot["latest"]], [pivot["final"]], s=70, facecolors="none", edgecolors="#D55E00", lw=1.2
    )
    axes[0].annotate(
        f"event {pivot['event_id']}",
        (pivot["latest"], pivot["final"]),
        textcoords="offset points",
        xytext=(-52, 8),
        fontsize=7,
    )
    save(figure, path, section)


def draw_loss_decomposition(path: Path, section: dict) -> None:
    names = [name for name, _ in CASCADES[1:]]
    labels = [label for _, label in CASCADES[1:]]
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True, layout="constrained")
    y = np.arange(len(names))
    for axis, population, title in zip(
        axes,
        ("development", "official"),
        ("(a) Development (pooled outer folds)", "(b) Official test (secondary)"),
        strict=True,
    ):
        rows = [section[population][name] for name in names]
        axis.barh(
            y - 0.2,
            [r["calls_only"] for r in rows],
            0.2,
            color="#56B4E9",
            label="calls only",
        )
        axis.barh(
            y,
            [r["severity_only"] for r in rows],
            0.2,
            color="#E69F00",
            label="values only",
        )
        total = np.array([r["total"] for r in rows])
        interval = np.array([r["total_ci"] for r in rows])
        axis.errorbar(
            total,
            y + 0.22,
            xerr=[total - interval[:, 0], interval[:, 1] - total],
            fmt="ko",
            ms=3,
            lw=0.8,
            capsize=2,
            label="total, 95% CI",
        )
        axis.axvline(0, color="#000000", lw=0.7)
        axis.set_title(title)
        axis.set_xlabel("loss change against persistence")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right")
    save(figure, path, section)


def draw_detection_curves(path: Path, section: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), layout="constrained")
    x = np.arange(len(BUDGETS))
    for axis, population, title in zip(
        axes,
        ("development", "official"),
        ("(a) Development", "(b) Official test (secondary)"),
        strict=True,
    ):
        entry = section[population]
        for offset, (name, label, color, marker, line) in zip(
            (-0.08, 0.0, 0.08), RANKINGS, strict=True
        ):
            found = np.array(entry["rankings"][name]["found"])
            interval = np.array(entry["rankings"][name]["ci"])
            axis.errorbar(
                x + offset,
                found,
                yerr=[found - interval[:, 0], interval[:, 1] - found],
                color=color,
                marker=marker,
                ls=line,
                ms=3.5,
                lw=1,
                capsize=2,
                label=label,
            )
        axis.axhline(entry["positives"], color="#777777", lw=0.8, ls=":")
        axis.set_xticks(x, [f"{float(b):.0%}\n({r})" for b, r in zip(BUDGETS, entry["reviewed"])])
        axis.set_xlabel("review budget (events reviewed)")
        axis.set_title(f"{title}, {entry['positives']} high risk")
    axes[0].set_ylabel("high-risk events found")
    axes[0].legend(loc="lower right")
    save(figure, path, section)


def draw_landmarks(path: Path, section: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), layout="constrained")
    x = np.arange(len(section["hours"]))
    for offset, (name, label, color, marker, line) in zip(
        (-0.12, -0.04, 0.04, 0.12), LANDMARK_PROCEDURES, strict=True
    ):
        entry = section["procedures"][name]
        loss = np.array(entry["loss"])
        interval = np.array(entry["loss_ci"])
        axes[0].errorbar(
            x + offset,
            loss,
            yerr=[loss - interval[:, 0], interval[:, 1] - loss],
            color=color,
            marker=marker,
            ls=line,
            ms=3.5,
            lw=1,
            capsize=1.5,
            label=label,
        )
        axes[1].plot(
            x + offset,
            entry["found"],
            color=color,
            marker=marker,
            ls=line,
            ms=3.5,
            lw=1,
            label=label,
        )
    for axis in axes:
        axis.set_xticks(x, [str(h) for h in section["hours"]])
        axis.set_xlabel("landmark (hours before closest approach)")
    axes[0].set_ylabel("challenge loss (95% CI)")
    axes[0].set_title("(a) Loss, same events at every landmark")
    axes[1].set_ylabel("high-risk events found")
    axes[1].set_title(f"(b) Found at 5% review, of {section['positives']}")
    axes[0].legend(loc="upper right")
    save(figure, path, section)


def draw_figures(folder: Path, data: dict, development: dict) -> None:
    with plt.rc_context(STYLE):
        draw_latest_vs_final(folder / "latest_vs_final.png", data["latest_vs_final"], development)
        draw_loss_decomposition(folder / "loss_decomposition.png", data["loss_decomposition"])
        draw_detection_curves(folder / "detection_curves.png", data["detection_curves"])
        draw_landmarks(folder / "landmarks.png", data["landmarks"])


# --------------------------------------------------------------------------- formatting


def num(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def signed(value: float, digits: int = 3) -> str:
    text = num(value, digits)
    return text if float(text) <= 0 else f"+{text}"


def interval(bounds, digits: int = 3, sign: bool = True) -> str:
    fmt = signed if sign else num
    return f"[{fmt(bounds[0], digits)}, {fmt(bounds[1], digits)}]"


def pvalue(value: float) -> str:
    if value >= 0.995:
        return num(value, 2)
    if value < 0.001:
        return f"{value:.4f}"
    return num(value, 3) if value < 0.05 else num(value, 2)


def count(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:.1f}"


def percent(share: float, digits: int = 1) -> str:
    return num(100 * share, digits)


def math_(text: str) -> str:
    return rf"\ensuremath{{{text}}}"


def tex(text: str) -> str:
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        (">=", r"$\geq$"),
        ("<=", r"$\leq$"),
    ):
        text = text.replace(old, new)
    return text


def rule_text(rule: str) -> str:
    if rule.startswith(">= "):
        return rf"$\geq{rule[3:]}$"
    return tex(rule)


def table(spec: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [rf"\begin{{tabular}}{{{spec}}}\toprule", " & ".join(header) + r"\\\midrule"]
    lines += [" & ".join(row) + r"\\" for row in rows]
    lines += [r"\bottomrule\end{tabular}"]
    return "%\n".join(lines) + "%"


# --------------------------------------------------------------------------- facts


class Facts:
    """Named values, each with the report key it was read from."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.section = ""

    def add(self, name: str, value: str, source: str, note: str) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro name must be letters only: {name}")
        if any(row[1] == name for row in self.rows):
            raise ValueError(f"macro defined twice: {name}")
        self.rows.append((self.section, name, value, source, note))

    def get(self, name: str) -> str:
        return next(row[2] for row in self.rows if row[1] == name)


def facts(reports: dict, data: dict) -> Facts:
    cascade, history, inference = reports["cascade"], reports["history"], reports["inference"]
    influence, shift, utility = reports["influence"], reports["shift"], reports["utility"]
    horizons = reports["horizons"]
    out = Facts()
    add = out.add
    primary = inference["primary"]

    out.section = "Populations"
    for population, prefix in (("development", "Dev"), ("official", "Off")):
        entry = utility["populations"][population]
        src = f"utility.json populations.{population}"
        add(f"{prefix}Events", count(entry["events"]), src, f"{population} events")
        add(f"{prefix}High", count(entry["positives"]), src, f"{population} high-risk events")
        mix = shift["transport"]["outcome_and_latest_risk"][population]
        src = f"shift.json transport.outcome_and_latest_risk.{population}"
        add(f"{prefix}Share", percent(mix["ended_high"]["share"]), src, "share ending high, %")
        for key, name in (
            ("ended_high_given_latest_high", "HighGivenAlert"),
            ("ended_high_given_latest_low", "HighGivenQuiet"),
        ):
            digits = 2 if mix[key]["share"] < 0.01 else 1
            digits = 0 if mix[key]["share"] >= 0.1 else digits
            add(f"{prefix}{name}", percent(mix[key]["share"], digits), src, f"{key}, %")
            add(f"{prefix}{name}N", count(mix[key]["count"]), src, f"{key}, count")
            add(f"{prefix}{name}Of", count(mix[key]["of"]), src, f"{key}, denominator")

    out.section = "H1 to H3 (development, primary)"
    for key, word, digits in (("H1", "HOne", 3), ("H2", "HTwo", 3), ("H3", "HThree", 0)):
        h = primary[key]
        src = f"inference.json primary.{key}"
        level = (lambda v: num(v, 3)) if digits else count
        diff = signed(h["estimate"], digits)
        add(f"{word}Challenger", level(h["levels"]["challenger"]), src, h["challenger"])
        add(f"{word}Comparator", level(h["levels"]["comparator"]), src, h["comparator"])
        add(f"{word}Diff", math_(diff), src, "challenger minus comparator")
        add(f"{word}CI", math_(interval(h["stratified"]["ci"], digits)), src, "95% interval")
        add(f"{word}P", pvalue(h["stratified"]["p_value"]), src, "unadjusted p")
        add(f"{word}Holm", num(h["p_holm"], 1), src, "Holm-adjusted p")
        add(
            f"{word}PUnstratified",
            pvalue(h["unstratified"]["p_value"]),
            src,
            "unstratified bootstrap p",
        )
        one = influence["contrasts"][key]
        src = f"influence.json contrasts.{key}"
        add(f"{word}Drivers", count(one["positives_driving"]), src, "positives that differ")
        add(
            f"{word}Removals",
            count(one["minimum_removals"]["removals"]),
            src,
            "fewest removals that end the sign",
        )
    reconciliation = inference["reconciliation"]
    add(
        "Reconciled",
        count(reconciliation["checked"]),
        "inference.json reconciliation",
        "comparisons recomputed with separate arithmetic",
    )
    add(
        "Mismatches",
        count(len(reconciliation["mismatches"])),
        "inference.json reconciliation",
        "mismatches",
    )

    out.section = "Experiment 1: optimising persistence"
    dev = cascade["development"]["procedures"]
    official = cascade["official"]["procedures"]
    add(
        "Candidates",
        count(cascade["candidates_per_procedure"]["tuned_cascade"]),
        "cascade.json candidates_per_procedure.tuned_cascade",
        "rules searched by the tuned cascade",
    )
    for population, entry, prefix in (
        ("development", dev, "Dev"),
        ("official", official, "Off"),
    ):
        src = f"cascade.json {population}.procedures"
        for name, short in (("persistence", "Persist"), ("tuned_cascade", "Cascade")):
            row = entry[name]
            add(f"{prefix}{short}Loss", num(row["esa_loss"]), f"{src}.{name}", "pooled loss")
            for part in ("tp", "fp", "fn"):
                add(
                    f"{prefix}{short}{part.upper()}",
                    count(row[part]),
                    f"{src}.{name}",
                    part,
                )
        row = entry["tuned_cascade"]["contrast_vs_persistence"]
        src = f"{src}.tuned_cascade.contrast_vs_persistence"
        add(f"{prefix}CascadeDiff", math_(signed(row["estimate"])), src, "loss difference")
        add(f"{prefix}CascadeCI", math_(interval(row["stratified"]["ci"])), src, "95% interval")
        add(f"{prefix}CascadeP", pvalue(row["stratified"]["p_value"]), src, "p")
    promotion = dev["threshold_promotion"]
    src = "cascade.json development.procedures.threshold_promotion"
    add("PromotionLoss", num(promotion["esa_loss"]), src, "narrow promotion loss")
    contrast = promotion["contrast_vs_persistence"]
    add("PromotionDiff", math_(signed(contrast["estimate"])), src, "difference")
    add("PromotionCI", math_(interval(contrast["stratified"]["ci"])), src, "95% interval")
    add("PromotionP", pvalue(contrast["stratified"]["p_value"]), src, "p, post hoc")
    add("PromotionTP", count(promotion["tp"]), src, "true positives")
    add("PromotionFP", count(promotion["fp"]), src, "false positives")
    claim = next(c for c in inference["claims"] if c["id"] == "R4-stability")
    add(
        "PromotionRepeats",
        count(claim["evidence"]["fits"]),
        "inference.json claims[R4-stability]",
        "repeat fits (of 100) choosing the narrow promotion",
    )
    ridge = cascade["development"]["diagnostics"]["severity_only_no_selection"]
    add(
        "RidgeLoss",
        num(ridge["esa_loss"]),
        "cascade.json development.diagnostics.severity_only_no_selection",
        "ridge severity on persistence's calls",
    )
    partitions = inference["variation"]["H1_partitions"]
    src = "inference.json variation.H1_partitions"
    add("PartitionFavourable", count(partitions["favourable"]), src, "of 20 partitions")
    add("PartitionMean", math_(signed(partitions["mean_delta"])), src, "mean H1 difference")
    add("PartitionSD", num(partitions["sd_delta"]), src, "SD over partitions")
    add(
        "ConditionalSD",
        num(inference["variation"]["conditional_sd"]["H1"]),
        "inference.json variation.conditional_sd.H1",
        "SD with fits fixed",
    )
    pivot = data["latest_vs_final"]["pivot_event"]
    src = "influence.json contrasts.H1; arrays"
    add("PivotEvent", str(pivot["event_id"]), src, "event H1 rests on")
    add("PivotLatest", math_(num(pivot["latest"], 2)), LABEL_ARRAYS, "its latest risk")
    add("PivotFinal", math_(num(pivot["final"], 2)), LABEL_ARRAYS, "its final risk")
    add("PivotWithout", math_(signed(pivot["delta_without"])), src, "H1 without it")

    out.section = "Experiment 2: adding history"
    summaries = history["summaries"]
    for population, prefix in (("development", "Dev"), ("official", "Off")):
        src = f"history.json summaries.{population}"
        for name, short in (
            ("ordered_history", "Ordered"),
            ("unordered_history", "Unordered"),
            ("snapshot_model", "Snapshot"),
            ("latest_cadence", "LatestCadence"),
            ("cadence_only", "Cadence"),
            ("sequence_model", "Sequence"),
        ):
            add(
                f"{prefix}{short}Loss",
                num(summaries[population][name]["esa_loss"]),
                f"{src}.{name}",
                "pooled loss",
            )
        for name, short in (
            ("persistence", "Persist"),
            ("history_ranking", "History"),
            ("snapshot_model", "Snapshot"),
        ):
            review = summaries[population][name]["review"]
            for budget, word in zip(BUDGETS, ("One", "Five", "Ten", "Twenty"), strict=True):
                add(
                    f"{prefix}{short}At{word}",
                    count(review[budget]["found"]),
                    f"{src}.{name}.review.{budget}",
                    "high-risk events found",
                )
    shuffles = [summaries["development"][f"ordered_shuffled_s{seed}"] for seed in (11, 12, 13)]
    src = "history.json summaries.development.ordered_shuffled_s11..13"
    add(
        "ShuffleLosses",
        ", ".join(num(s["esa_loss"]) for s in shuffles),
        src,
        "shuffled-order refit losses",
    )
    add(
        "ShuffleFound",
        ", ".join(count(s["review"]["0.05"]["found"]) for s in shuffles),
        src,
        "found at 5%",
    )

    def contrast_of(population, challenger, comparator, metric, budget=0.05):
        matches = [
            (i, c)
            for i, c in enumerate(history["contrasts"])
            if (c["population"], c["challenger"], c["comparator"], c["metric"])
            == (population, challenger, comparator, metric)
            and (metric == "esa_loss" or c["budget"] == budget)
        ]
        if len(matches) != 1:
            raise ValueError(f"contrast not unique: {population} {challenger} {comparator}")
        return matches[0]

    for name, args, digits in (
        ("OrderVsUnordered", ("development", "ordered_history", "unordered_history"), 3),
        ("OrderVsSnapshot", ("development", "ordered_history", "snapshot_model"), 3),
        ("OrderVsCadence", ("development", "ordered_history", "latest_cadence"), 3),
        ("OffOrderVsCascade", ("official", "ordered_history", "tuned_cascade"), 3),
    ):
        i, c = contrast_of(*args, "esa_loss")
        src = f"history.json contrasts[{i}]"
        add(f"{name}Diff", math_(signed(c["estimate"], digits)), src, "loss difference")
        add(f"{name}CI", math_(interval(c["stratified"]["ci"], digits)), src, "95% interval")
        add(f"{name}P", pvalue(c["stratified"]["p_value"]), src, "p")
    for name, args, budget in (
        ("OneBudget", ("development", "history_ranking", "persistence"), 0.01),
        ("OffRank", ("official", "history_ranking", "persistence"), 0.05),
        ("OffRankVsSnapshot", ("official", "history_ranking", "snapshot_model"), 0.05),
    ):
        i, c = contrast_of(*args, "high_risk_found", budget)
        src = f"history.json contrasts[{i}]"
        add(f"{name}Diff", math_(signed(c["estimate"], 0)), src, "events found, difference")
        add(f"{name}CI", math_(interval(c["stratified"]["ci"], 0)), src, "95% interval")
        add(f"{name}P", pvalue(c["stratified"]["p_value"]), src, "p, unadjusted")
    low, high = sorted(
        c["estimate"]
        for c in history["contrasts"]
        if c["group"] == "fixed_learner"
        and c["challenger"].startswith("ordered_history__")
        and c["metric"] == "esa_loss"
    )
    add(
        "FixedLearnerRange",
        math_(f"{signed(low)}") + " and " + math_(f"{signed(high)}"),
        "history.json contrasts (group fixed_learner)",
        "ordered minus order-free with one learner",
    )
    for population, prefix in (("development", "Dev"), ("official", "Off")):
        queue = utility["populations"][population]["queues"]
        rule = queue["latest_risk_alert_rule"]
        src = f"utility.json populations.{population}.queues.latest_risk_alert_rule"
        add(f"{prefix}Alerts", count(rule["alerts"]), src, "events at or above -6")
        add(f"{prefix}AlertFound", count(rule["found"]), src, "of them high")
        add(f"{prefix}AlertMissed", count(rule["missed"]), src, "high events below -6")
        escalation = queue["escalation"]["budgets"]["0.05"]["rankings"]
        src = f"utility.json populations.{population}.queues.escalation.budgets.0.05"
        add(f"{prefix}EscLatest", count(escalation["latest_risk"]["found"]), src, "below -6")
        add(f"{prefix}EscHistory", count(escalation["history"]["found"]), src, "below -6")
    composition = utility["populations"]["official"]["queues"]["all_events"]["budgets"]["0.05"][
        "rankings"
    ]["history"]["composition"]
    src = "utility.json populations.official.queues.all_events.budgets.0.05"
    add(
        "OffHistoryAlertedFound",
        count(composition["already_alerted"]["found"]),
        src,
        "history finds among alerted events",
    )
    add(
        "OffHistoryBelowFound",
        count(composition["below_threshold"]["found"]),
        src,
        "history finds below -6",
    )

    out.section = "Experiment 3: lead time"
    pairs = data["landmarks"]
    add("LandmarkEvents", count(pairs["events"]), "horizons.json landmarks.96", "common cohort")
    add("LandmarkHigh", count(pairs["positives"]), "horizons.json landmarks.96", "positives")
    for name, short in (("persistence", "Persist"), ("ordered_history", "Ordered")):
        values = pairs["procedures"][name]
        for hour, loss, found in zip(pairs["hours"], values["loss"], values["found"]):
            word = {96: "NinetySix", 72: "SeventyTwo", 48: "FortyEight"}.get(hour)
            word = word or {36: "ThirtySix", 24: "TwentyFour"}[hour]
            src = f"horizons.json landmarks.{hour}.common_cohort.procedures.{name}"
            add(f"Lm{short}Loss{word}", num(loss), src, "loss")
            add(f"Lm{short}Found{word}", count(found), src, "found at 5%")
    contrast = horizons["landmarks"]["36"]["common_cohort"]["contrasts"]
    row = contrast["ordered_history_minus_tuned_cascade"]["esa_loss"]
    src = "horizons.json landmarks.36.common_cohort.contrasts.ordered_history_minus_tuned_cascade"
    add("LmOrderVsCascadeDiff", math_(signed(row["estimate"])), src, "at 36 h")
    add("LmOrderVsCascadeCI", math_(interval(row["ci"])), src, "95% interval")
    for hour, word in (("96", "NinetySix"), ("72", "SeventyTwo")):
        entry = horizons["hazard"]["landmarks"][hour]["evaluation"]
        src = f"horizons.json hazard.landmarks.{hour}.evaluation"
        for key, short in (("auc", "Auc"), ("brier", "Brier")):
            row = entry[key]["hazard_minus_latest_risk"]
            digits = 3 if key == "auc" else 5
            add(
                f"Hazard{short}{word}",
                math_(signed(row["estimate"], digits)),
                src,
                f"{key}, hazard minus latest-risk model",
            )
            add(
                f"Hazard{short}CI{word}",
                math_(interval(row["ci"], digits)),
                src,
                "95% interval",
            )

    out.section = "Transfer, calibration and risk control"
    models = shift["transport"]["overlap"]
    auc = models["logistic"]
    src = "shift.json transport.overlap.logistic"
    add("DomainAuc", num(auc["auc"]), src, "cross-fitted domain classifier AUC")
    add("DomainAucCI", math_(interval(auc["auc_ci"], 3, sign=False)), src, "95% interval")
    add(
        "DomainAucBoosted",
        num(models["hist_gradient_boosting"]["auc"]),
        "shift.json transport.overlap.hist_gradient_boosting",
        "AUC, boosted trees",
    )
    add(
        "DomainPredictors",
        count(shift["transport"]["predictors"]),
        "shift.json transport.predictors",
        "predictors",
    )
    weights = shift["transport"]["weighting"]["official_reweighted_to_development"]["H3"]
    estimates = [g["estimate"] for g in weights["grid"]]
    src = "shift.json transport.weighting.official_reweighted_to_development.H3"
    add("ReweightLow", math_(signed(min(estimates))), src, "recall difference, lowest")
    add("ReweightHigh", math_(signed(max(estimates))), src, "recall difference, highest")
    scenario = utility["prevalence_scenario"]["source"]["official"]["targets"]["development"]
    row = scenario["budgets"]["0.05"]["contrasts"]["history_minus_latest_risk"]
    src = "utility.json prevalence_scenario.source.official.targets.development"
    add("ScenarioRecall", math_(signed(row["recall_difference"])), src, "recall difference")
    add("ScenarioRecallCI", math_(interval(row["recall_difference_ci"])), src, "95% interval")
    raised = utility["prevalence_scenario"]["source"]["development"]["targets"]["official"]
    row = raised["budgets"]["0.05"]["contrasts"]["history_minus_latest_risk"]
    add(
        "ScenarioDevRecall",
        math_(signed(row["recall_difference"])),
        "utility.json prevalence_scenario.source.development.targets.official",
        "development scores at official prevalence, recall difference",
    )
    recall = (
        summaries["official"]["history_ranking"]["review"]["0.05"]["found"]
        - summaries["official"]["persistence"]["review"]["0.05"]["found"]
    ) / utility["populations"]["official"]["positives"]
    add("OffRecallDiff", math_(signed(recall)), "history.json summaries.official", "recall gain")
    values = inference["calibration_audit"]["evidence"][0]["values"]
    for population, prefix in (("development", "Dev"), ("official", "Off")):
        add(
            f"{prefix}Expected",
            num(values[population]["expected_positives"], 1),
            f"inference.json calibration_audit.evidence[0].values.{population}",
            "expected high events from ordered-history probabilities",
        )
    control = utility["risk_control"]
    split = control["split"]["0.5"]
    src = "utility.json risk_control.split.0.5"
    add("CalEvents", count(split["calibration_events"]), src, "calibration events")
    add("CalHigh", count(split["calibration_positives"]), src, "calibration positives")
    add("EvalHigh", count(split["evaluation_positives"]), src, "held-out positives")
    needed = control["positives_needed_with_zero_misses"]["0.1"]
    src = "utility.json risk_control.positives_needed_with_zero_misses.0.1"
    add("NeedShare", count(needed["bonferroni_latest_risk_fraction"]), src, "share families")
    add("NeedThreshold", count(needed["bonferroni_latest_risk_threshold"]), src, "thresholds")
    chosen = split["targets"]["0.1"]["latest_risk_threshold"]["sequential"]
    src = "utility.json risk_control.split.0.5.targets.0.1.latest_risk_threshold.sequential"
    if chosen["rule"] != ">= -15":
        raise ValueError("the certified threshold changed; rewrite the text that names it")
    add("CertThreshold", math_("-15"), src, "certified latest-risk threshold")
    evaluation = chosen["evaluation"]
    add("CertMisses", count(evaluation["misses"]), src, "held-out misses")
    add("CertWorkload", num(100 * evaluation["workload_fraction"], 0), src, "workload, %")
    baseline_missed = evaluation["positives"] - (
        evaluation["found"] - evaluation["additional_found"]
    )
    add("CertBaselineMisses", count(baseline_missed), src, "held-out misses of the -6 rule")
    bonferroni = split["targets"]["0.1"]
    if any(m["bonferroni"]["state"] != "infeasible" for m in bonferroni.values()):
        raise ValueError("a Bonferroni rule became feasible; rewrite the text")

    out.section = "Claim table"
    statuses = claim_counts(inference)
    src = "inference.json claims"
    add("Claims", count(len(inference["claims"])), src, "claims")
    for status, name in (
        ("supported", "ClaimsSupported"),
        ("inconclusive", "ClaimsInconclusive"),
        ("contradicted", "ClaimsContradicted"),
        ("exploratory", "ClaimsExploratory"),
    ):
        add(name, count(statuses[status]), src, status)
    if sum(statuses.values()) != len(inference["claims"]):
        raise ValueError("unexpected claim status")
    return out


# --------------------------------------------------------------------------- tables


def tables(reports: dict) -> dict[str, str]:
    cascade, history, inference = reports["cascade"], reports["history"], reports["inference"]
    influence, shift, utility = reports["influence"], reports["shift"], reports["utility"]
    horizons = reports["horizons"]
    result = {}

    rows = []
    for key, label, metric, digits in (
        ("H1", "Tuned cascade vs.\\ persistence", "loss", 3),
        ("H2", "Ordered history vs.\\ tuned cascade", "loss", 3),
        ("H3", "History vs.\\ latest-risk ranking", "found at 5\\%", 0),
    ):
        h = inference["primary"][key]
        level = (lambda v: num(v, 3)) if digits else count
        verdict = "not supported"
        if h["favourable_direction"] and h["p_holm"] <= 0.05:
            verdict = "supported"
        rows.append(
            [
                key,
                label,
                metric,
                f"{level(h['levels']['challenger'])} / {level(h['levels']['comparator'])}",
                f"${signed(h['estimate'], digits)}$ ${interval(h['stratified']['ci'], digits)}$",
                f"{pvalue(h['stratified']['p_value'])} ({num(h['p_holm'], 1)})",
                verdict,
            ]
        )
    result["FourHypothesisTable"] = table(
        "@{}llllllp{0.11\\linewidth}@{}",
        ["", "Challenger vs.\\ comparator", "Metric", "Values", "Difference [95\\% CI]"]
        + ["$p$ (Holm)", "Verdict"],
        rows,
    )

    dev, official = cascade["development"]["procedures"], cascade["official"]["procedures"]
    rows, full = [], []
    for name, label in CASCADES:
        d, o = dev[name], official[name]
        cells = [label, num(d["esa_loss"])]
        for entry in (d, o):
            contrast = entry.get("contrast_vs_persistence")
            text = (
                f"${signed(contrast['estimate'])}$ ${interval(contrast['stratified']['ci'])}$"
                if contrast
                else "--"
            )
            if entry is d:
                cells += [text, f"{d['tp']}/{d['fp']}", num(o["esa_loss"])]
            else:
                cells += [text]
        rows.append(cells)
        for population, entry in (("Dev.", d), ("Off.", o)):
            full.append(
                [
                    label if population == "Dev." else "",
                    population,
                    f"{num(entry['esa_loss'])} "
                    f"${interval(entry['loss_interval']['stratified']['ci'], sign=False)}$",
                    f"{entry['tp']}/{entry['fp']}/{entry['fn']}",
                    num(entry["f2"]),
                    num(entry["mse_hr"]),
                    num(entry["raw_mae_high_risk"]),
                    num(entry["mae"]),
                ]
            )
    result["FourCascadeTable"] = table(
        "@{}lrlrrl@{}",
        ["Procedure", "Dev.\\ $L$", "$\\Delta$ vs.\\ persistence", "TP/FP", "Off.\\ $L$"]
        + ["$\\Delta$ (official)"],
        rows,
    )
    result["FourCascadeFullTable"] = table(
        "@{}lllrrrrr@{}",
        ["Procedure", "Set", "$L$ [95\\% CI]", "TP/FP/FN", "$F_2$", "MSE$^+$", "MAE$^+$", "MAE"],
        full,
    )

    repeats = cascade["repeated_partitions"]["procedures"]
    rows = []
    for name, label in CASCADES[1:]:
        r = repeats[name]
        rows.append(
            [
                label,
                str(dev[name]["fits_selecting_identity"]),
                str(r["fits_selecting_identity"]),
                f"{num(r['median_loss'])} ({num(r['min_loss'])}--{num(r['max_loss'])})",
                str(r["partitions_better_than_persistence"]),
            ]
        )
    result["FourPartitionTable"] = table(
        "@{}lrrlr@{}",
        ["Procedure", "Identity (of 5)", "Identity (of 100)", "Median loss (range)"]
        + ["Better (of 20)"],
        rows,
    )

    summaries = history["summaries"]
    rows, full = [], []
    for name, label in FAMILIES:
        d, o = summaries["development"][name], summaries["official"][name]
        key = "history_ranking" if name == "ordered_history" else name
        ranked_d, ranked_o = summaries["development"][key], summaries["official"][key]
        selection = history["selections"].get(name)
        has_count = selection and "n_features" in selection[0]
        features = str(selection[0]["n_features"]) if has_count else "--"
        found = "/".join(count(round(ranked_d["review"][b]["found"], 1)) for b in BUDGETS)
        rows.append(
            [
                label,
                features,
                num(d["esa_loss"]),
                num(ranked_d["average_precision"]),
                found,
                num(o["esa_loss"]),
                count(ranked_o["review"]["0.05"]["found"]),
            ]
        )
        full.append(
            [
                label,
                f"{d['tp']}/{d['fp']}",
                num(d["mse_hr"]),
                count(ranked_d["positive_ranks"]["median"]),
                "/".join(count(ranked_o["review"][b]["found"]) for b in BUDGETS),
            ]
        )
    result["FourHistoryTable"] = table(
        "@{}lrrrlrr@{}",
        ["Forecast", "Features", "Dev.\\ $L$", "AP", "Found at 1/5/10/20\\%", "Off.\\ $L$"]
        + ["Off.\\ at 5\\%"],
        rows,
    )
    result["FourHistoryFullTable"] = table(
        "@{}lrrrl@{}",
        ["Forecast", "Dev.\\ TP/FP", "MSE$^+$", "Median rank", "Off.\\ found at 1/5/10/20\\%"],
        full,
    )

    labels = dict(FAMILIES)
    labels.update(
        {
            "standin_threshold": "Stand-in threshold",
            "history_ranking": "History ranking",
            "ordered_shuffled_s11": "Shuffled, seed 11",
            "ordered_shuffled_s12": "Shuffled, seed 12",
            "ordered_shuffled_s13": "Shuffled, seed 13",
        }
    )
    rows = []
    for c in history["contrasts"]:
        if c["group"] != "chronology" or c["population"] != "development":
            continue
        loss = c["metric"] == "esa_loss"
        digits = 3 if loss else 0
        rows.append(
            [
                labels[c["comparator"]],
                "loss" if loss else "found at 5\\%",
                f"${signed(c['estimate'], digits)}$",
                f"${interval(c['stratified']['ci'], digits)}$",
                pvalue(c["stratified"]["p_value"]),
            ]
        )
    result["FourChronologyTable"] = table(
        "@{}llrlr@{}",
        ["History minus", "Metric", "Difference", "95\\% CI", "$p$"],
        rows,
    )

    names = {
        "H1": "H1",
        "H2": "H2",
        "H3": "H3",
        "dev_promotion": "Narrow promotion (dev.)",
        "official_cascade": "Official cascade",
        "official_history_loss": "Official history loss",
        "official_history_ranking": "Official history ranking",
    }
    rows = []
    for key, label in names.items():
        c = influence["contrasts"][key]
        digits = 3 if c["metric"] == "esa_loss" else 0
        out = c["leave_one_positive_out"]
        removal = c["minimum_removals"]
        fewest = str(removal["removals"])
        if removal["status"] != "exact_minimum":
            fewest = f"$\\leq${fewest}"
        rows.append(
            [
                label,
                f"${signed(c['estimate'], digits)}$",
                f"{c['positives_driving']} of {c['positives']}",
                f"${signed(out['min'], digits)}$ to ${signed(out['max'], digits)}$",
                fewest,
            ]
        )
    result["FourInfluenceTable"] = table(
        "@{}lrlll@{}",
        ["Contrast", "Estimate", "Positives that differ", "Leave-one-positive-out"]
        + ["Removals to end sign"],
        rows,
    )

    rows = []
    for population, label in (("development", "Development"), ("official", "Official")):
        queues = utility["populations"][population]["queues"]
        for queue, qlabel in (("all_events", "all events"), ("escalation", "below $-6$")):
            for budget in BUDGETS:
                entry = queues[queue]["budgets"][budget]
                contrast = entry["contrasts"]["history_minus_latest_risk"]
                rows.append(
                    [
                        label,
                        qlabel,
                        f"{float(budget):.0%}".replace("%", "\\%"),
                        count(entry["reviewed"]),
                        "/".join(
                            count(round(entry["rankings"][n]["found"], 1)) for n, *_ in RANKINGS
                        ),
                        f"${signed(contrast['found_difference'], 0)}$ "
                        f"${interval(contrast['stratified']['ci'], 0)}$",
                    ]
                )
    result["FourQueueTable"] = table(
        "@{}lllrll@{}",
        ["Set", "Queue", "Budget", "Reviewed", "Latest/cascade/history"]
        + ["History $-$ latest [95\\% CI]"],
        rows,
    )

    rows = []
    family_labels = {
        "latest_risk_threshold": "Latest-risk threshold",
        "latest_risk_fraction": "Latest-risk share",
        "cascade_fraction": "Cascade share",
        "history_fraction": "History share",
    }
    split = utility["risk_control"]["split"]["0.5"]["targets"]["0.1"]
    for family, label in family_labels.items():
        for method in ("empirical", "sequential", "bonferroni"):
            entry = split[family][method]
            evaluation = entry["evaluation"]
            if entry["state"] != "feasible":
                rows.append([label, method, "infeasible", "--", "--", "--"])
                continue
            rows.append(
                [
                    label,
                    method,
                    rule_text(entry["rule"]),
                    f"{evaluation['misses']}/{evaluation['positives']}",
                    f"{100 * evaluation['workload_fraction']:.0f}\\%",
                    f"{evaluation['additional_found']}",
                ]
            )
    result["FourRiskTable"] = table(
        "@{}lllrrr@{}",
        ["Family", "Method", "Rule", "Held-out misses", "Reviewed", "Extra found"],
        rows,
    )

    rows = []
    mix = shift["transport"]["outcome_and_latest_risk"]
    for key, label in (
        ("ended_high", "Ends high"),
        ("ended_high_given_latest_high", "Ends high, latest $\\geq-6$"),
        ("ended_high_given_latest_low", "Ends high, latest $<-6$"),
        ("latest_high_given_ended_high", "Latest $\\geq-6$, ends high"),
        ("latest_high_given_ended_low", "Latest $\\geq-6$, ends low"),
    ):
        cells = [label]
        for population in ("development", "official"):
            e = mix[population][key]
            cells.append(
                f"{e['count']:,}/{e['of']:,} = {100 * e['share']:.2f}\\% "
                f"({100 * e['ci95'][0]:.2f}--{100 * e['ci95'][1]:.2f})"
            )
        rows.append(cells)
    result["FourTransportTable"] = table(
        "@{}lll@{}", ["Share", "Development", "Official test"], rows
    )

    hours = sorted((int(h) for h in horizons["landmarks"]), reverse=True)
    rows = []
    for name, label, *_ in LANDMARK_PROCEDURES:
        cells = [label]
        for hour in hours:
            e = horizons["landmarks"][str(hour)]["common_cohort"]["procedures"][name]
            cells.append(f"{num(e['esa_loss']['estimate'], 2)} ({count(e['found_at_budget'])})")
        rows.append(cells)
    result["FourLandmarkTable"] = table(
        "@{}lrrrrr@{}", ["Procedure"] + [f"{h} h" for h in hours], rows
    )

    rows = []
    for pair, label in (
        ("96_to_72", "96 to 72 h"),
        ("72_to_48", "72 to 48 h"),
        ("48_to_36", "48 to 36 h"),
        ("36_to_24", "36 to 24 h"),
    ):
        procedures = horizons["pairs"][pair]["common_cohort"]["procedures"]
        for name, plabel, *_ in LANDMARK_PROCEDURES:
            e = procedures[name]["all"]
            rows.append(
                [
                    label if name == "persistence" else "",
                    plabel,
                    f"${signed(e['esa_loss']['estimate'])}$ ${interval(e['esa_loss']['ci'])}$",
                    f"${signed(e['found_at_budget']['estimate'], 1)}$",
                    f"${signed(e['calls']['estimate'], 0)}$",
                ]
            )
    result["FourWaitingTable"] = table(
        "@{}lllrr@{}",
        ["Wait", "Procedure", "Loss change [95\\% CI]", "Found at 5\\%", "Called high"],
        rows,
    )

    rows = []
    for hour in hours:
        entry = horizons["hazard"]["landmarks"][str(hour)]
        f = entry["feasibility"]
        rows.append(
            [
                f"{hour} h",
                str(f["crossings"]),
                str(min(f["training_crossings_by_fold"])),
                f"{100 * f['share_localised_within_one_bin']:.1f}\\%",
                "fitted" if f["feasible"] else "not fitted",
            ]
        )
    result["FourHazardTable"] = table(
        "@{}rrrrl@{}",
        ["Landmark", "Later crossings", "Fewest training crossings", "Localised", "Model"],
        rows,
    )

    rows = [
        [claim["id"].replace("_", "-"), claim["status"], tex(claim["claim"])]
        for claim in inference["claims"]
    ]
    result["FourClaimTable"] = table("@{}llp{0.62\\linewidth}@{}", ["ID", "Status", "Claim"], rows)
    return result


# --------------------------------------------------------------------------- outputs


def render_tex(reports: dict, data: dict) -> str:
    lines = [
        "% Generated by scripts/render_r4.py from experiments/r4/*.json. Do not hand-edit.",
    ]
    lines += [rf"\newcommand{{\Four{n}}}{{{v}}}" for _, n, v, _, _ in facts(reports, data).rows]
    lines += [rf"\newcommand{{\{n}}}{{%" + "\n" + v + "\n}" for n, v in tables(reports).items()]
    return "\n".join(lines) + "\n"


def plain(value: str) -> str:
    """A macro value as Markdown text."""
    value = re.sub(r"\\ensuremath\{([^{}]*)\}", r"\1", value)
    return value.replace("\\", "")


def render_doc(reports: dict, data: dict) -> str:
    lines = [
        "# Round 4 results",
        "",
        "Generated by `scripts/render_r4.py`; do not edit by hand. Every value is read from a",
        "report in `experiments/r4/` or from a saved array, and the source column names it.",
        "`python scripts/render_r4.py --check` fails if this file, the paper macros or the",
        "figure data no longer match the reports.",
        "",
        "**All of round 4 is retrospective.** Every evaluation label was examined in earlier",
        "rounds. H1 to H3 were fixed before the round 4 runs; everything else is exploratory.",
        "Intervals are 95% paired event bootstraps with the fits held fixed, so they leave out",
        "refit variation. See [R4_DEVIATIONS.md](R4_DEVIATIONS.md).",
        "",
        "## Verdicts",
        "",
        "| | Contrast (development) | Values | Difference (95% CI) | p (Holm) | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for key, label, digits in (
        ("H1", "tuned cascade - persistence, challenge loss", 3),
        ("H2", "ordered history - tuned cascade, challenge loss", 3),
        ("H3", "history ranking - latest risk, high events found at 5% review", 0),
    ):
        h = reports["inference"]["primary"][key]
        level = (lambda v: num(v, 3)) if digits else count
        lines.append(
            f"| {key} | {label} | {level(h['levels']['challenger'])} vs "
            f"{level(h['levels']['comparator'])} | {signed(h['estimate'], digits)} "
            f"{interval(h['stratified']['ci'], digits)} | "
            f"{pvalue(h['stratified']['p_value'])} ({num(h['p_holm'], 1)}) | not supported |"
        )
    lines += [
        "",
        "Not supported means no demonstrated advantage. It is not evidence of equivalence.",
    ]
    section = None
    for part, name, value, source, note in facts(reports, data).rows:
        if part != section:
            section = part
            lines += ["", f"## {part}", "", "| Macro | Value | Meaning | Source |"]
            lines.append("|---|---|---|---|")
        lines.append(f"| `\\Four{name}` | {plain(value)} | {note} | `{source}` |")
    lines += [
        "",
        "## Figures and arrays",
        "",
        "| Figure (`paper/figures/r4/`) | Data |",
        "|---|---|",
        f"| `latest_vs_final.png` | `{CASCADE_ARRAYS}` (latest risk), `{LABEL_ARRAYS}` (final"
        " risk), rules in `cascade.json` |",
        "| `loss_decomposition.png` | `cascade.json`, `procedures.*.decomposition` |",
        "| `detection_curves.png` | `utility.json`, `queues.all_events.budgets` |",
        "| `landmarks.png` | `horizons.json`, `landmarks.*.common_cohort` |",
        "",
        "The plotted values are in `paper/figures/r4/figure_data.json`. Array digests:",
        "",
    ]
    lines += [
        f"- {key}: `{value}`" for key, value in data["latest_vs_final"]["arrays_sha256"].items()
    ]
    return "\n".join(lines) + "\n"


def lf(text: str) -> str:
    return text.replace("\r\n", "\n")


def check(tex_path: Path, figures: Path, doc: Path, reports: dict, data: dict) -> list[str]:
    problems = []
    for path, expected in (
        (tex_path, render_tex(reports, data)),
        (doc, render_doc(reports, data)),
        (figures / DATA_NAME, data_text(data)),
    ):
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif lf(path.read_text(encoding="utf-8")) != expected:
            problems.append(f"stale: {path}")
    for name in FIGURE_NAMES:
        path = figures / f"{name}.png"
        if not path.is_file():
            problems.append(f"missing: {path}")
            continue
        with Image.open(path) as image:
            if image.info.get("Source") != data_digest(data[name]):
                problems.append(f"stale: {path}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--doc", type=Path, default=DOC)
    args = parser.parse_args(argv)
    reports = load_reports()
    development = load_development()
    data = figure_data(reports, development)
    if args.check:
        problems = check(args.tex, args.figures, args.doc, reports, data)
        for line in problems:
            print(f"FAIL: {line}", file=sys.stderr)
        if not problems:
            print("round 4 outputs match the reports")
        return 1 if problems else 0
    if any(
        isinstance(v, float) and not math.isfinite(v)
        for v in data["latest_vs_final"]["pivot_event"].values()
    ):
        raise ValueError("non-finite figure data")
    for path, text in (
        (args.tex, render_tex(reports, data)),
        (args.doc, render_doc(reports, data)),
        (args.figures / DATA_NAME, data_text(data)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        print(f"wrote {path}")
    draw_figures(args.figures, data, development)
    print(f"wrote {len(FIGURE_NAMES)} figures to {args.figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
