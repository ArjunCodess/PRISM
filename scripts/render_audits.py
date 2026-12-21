"""Render the audits and the saved revision results as LaTeX macros, tables and one figure.

Reads experiments/review_budget.json, experiments/atom_shift.json and the saved reports in
ml/artifacts/fmts_review. Nothing is refitted, resampled or drawn at random here, so equal
inputs give equal outputs.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
BUDGET = ROOT / "experiments/review_budget.json"
SHIFT = ROOT / "experiments/atom_shift.json"
EVIDENCE = ROOT / "ml/artifacts/fmts_review"
TEX = ROOT / "paper/audit_results.tex"
FIGURE = ROOT / "docs/figures/review-sensitivity.png"

SEEDS = (42, 43, 44, 45, 46)
# (label, key in review_budget.json, key in atom_shift.json)
SPLITS = [(f"Seed {s}", f"redraw_seed{s}", f"esa_seed{s}_test") for s in SEEDS]
SPLITS.append(("Official", "official", "esa_seed42_official"))
BUDGETS = ("1", "5", "10", "20")
RANKINGS = ("combined", "persistence", "direct")
COMPARATORS = ("direct", "persistence", "old_hurdle")
MODELS = {
    "persistence": "Persistence",
    "direct": "Direct",
    "residual": "Residual",
    "mixture_mean": "Mixture mean",
    "old_hurdle": "Prior hurdle",
    "decision_hurdle": "Guarded",
}
POPULATIONS = (("test", "Local test, seed 42"), ("official", "Official transfer"))

INK, MUTED, GRID = "#191919", "#5f5f5f", "#e4e4e4"
RANKING_COLORS = {"persistence": "#257de0", "combined": "#f47230", "direct": "#00b894"}
SPLIT_COLORS = {"esa_seed42_official": "#6a4ce2", "esa_seed42_test": "#008a17"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_evidence(directory=EVIDENCE):
    """Only the parts of the saved revision reports that the tables use."""
    directory = Path(directory)
    redraws = {}
    for seed in SEEDS:
        report = load(directory / f"esa_seed{seed}.json")
        redraws[str(seed)] = {
            "candidates": report["selection"]["candidates"],
            "parameters": report["selection"]["decision_parameters"],
            "evaluations": report["evaluations"],
        }
    return {
        "redraws": redraws,
        "strata": load(directory / "paired_strata.json"),
        "simulation": load(directory / "simulation_aggregate.json"),
    }


def digest(*reports):
    """SHA-256 of the parsed inputs, so line endings do not matter."""
    text = json.dumps(reports, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def probability(value):
    if value >= 0.9995:
        return "1"
    if value >= 0.001:
        return f"{value:.3f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def bounds(interval, signed=True):
    if interval["percentile_95"] is None:
        return "[--]"
    low, high = interval["percentile_95"]
    return f"[{low:+.3f},{high:+.3f}]" if signed else f"[{low:.3f},{high:.3f}]"


def observed_row(split):
    return next(r for r in split["curve"] if r["atom_mass"] == split["observed_atom_mass"])


def macros(budget, shift):
    official = budget["splits"]["official"]
    focal = official["budgets"]["10"]
    values = {
        "OfficialLow": f"{official['guarded_low_calls']:,}",
        "OfficialMisses": official["misses_before_review"],
        "FocalReviews": focal["reviews"],
        "FocalRandom": f"{focal['random']['expected_captured']:.1f}",
    }
    for name in RANKINGS:
        row = focal["rankings"][name]
        values[f"Focal{name.title()}"] = row["captured"]
        values[f"Focal{name.title()}Residual"] = row["residual_misses"]
        values[f"Twenty{name.title()}"] = official["budgets"]["20"]["rankings"][name]["captured"]
    for prefix, key in (("Official", "esa_seed42_official"), ("Local", "esa_seed42_test")):
        split = shift["splits"][key]
        root = split["direct_vs_guarded_crossover"]
        gap = observed_row(split)["guarded_minus"]["direct"]
        values[f"{prefix}Mass"] = f"{split['observed_atom_mass']:.3f}"
        values[f"{prefix}Cross"] = f"{root['atom_mass']:.3f}"
        values[f"{prefix}CrossCI"] = bounds(root["bootstrap_atom_mass"], signed=False)
        values[f"{prefix}Gap"] = f"{gap['difference']:+.3f}"
        values[f"{prefix}GapCI"] = bounds(gap["bootstrap"])
    roots = [
        shift["splits"][key]["direct_vs_guarded_crossover"]["atom_mass"]
        for _, _, key in SPLITS[:-1]
    ]
    values["RedrawCrossMin"] = f"{min(roots):.3f}"
    values["RedrawCrossMax"] = f"{max(roots):.3f}"
    return [rf"\newcommand{{\Audit{name}}}{{{value}}}" for name, value in values.items()]


def budget_table(budget):
    lines = [
        r"\newcommand{\AuditBudgetTable}{%",
        r"\begin{tabular}{lrrr" + "rrl" * len(RANKINGS) + r"}\hline",
        " & & & "
        + "".join(rf"& \multicolumn{{3}}{{c}}{{{name.title()}}} " for name in RANKINGS)
        + r"\\",
        r"Split & \% & Reviews & Random" + r" & C & R & $P$" * len(RANKINGS) + r"\\\hline",
    ]
    for label, key, _ in SPLITS:
        for percent in BUDGETS:
            row = budget["splits"][key]["budgets"][percent]
            cells = [
                label if percent == BUDGETS[0] else "",
                percent,
                str(row["reviews"]),
                f"{row['random']['expected_captured']:.2f}",
            ]
            for name in RANKINGS:
                result = row["rankings"][name]
                cells += [
                    str(result["captured"]),
                    str(result["residual_misses"]),
                    f"${probability(result['random_tail_probability'])}$",
                ]
            lines.append(" & ".join(cells) + r"\\")
        lines[-1] += r"\hline"
    return [*lines, r"\end{tabular}}"]


def shift_table(shift):
    lines = [
        r"\newcommand{\AuditShiftTable}{%",
        r"\begin{tabular}{lrllll}\hline",
        r" & & & \multicolumn{3}{c}{Guarded MAE minus comparator at observed mass}\\",
        r"Split & Mass & Crossover & Direct & Persistence & Prior hurdle\\\hline",
    ]
    for label, _, key in SPLITS:
        split = shift["splits"][key]
        root = split["direct_vs_guarded_crossover"]
        mass = "--" if root["atom_mass"] is None else f"{root['atom_mass']:.3f}"
        cells = [
            label,
            f"{split['observed_atom_mass']:.3f}",
            f"${mass}$ ${bounds(root['bootstrap_atom_mass'], signed=False)}$",
        ]
        gaps = observed_row(split)["guarded_minus"]
        for name in COMPARATORS:
            gap = gaps[name]
            cells.append(f"${gap['difference']:+.3f}$ ${bounds(gap['bootstrap'])}$")
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def number(value, digits=3):
    return "--" if value is None else f"{value:.{digits}f}"


def esa_loss(row):
    if row["esa_loss"] is not None:
        return number(row["esa_loss"])
    return "--" if row["esa_undefined"] == "no positives" else r"$\infty$"


def signed_ci(entry):
    low, high = entry["ci95"]
    return f"${entry['difference']:+.3f}$ $[{low:+.3f},{high:+.3f}]$"


def percent(value):
    return "--" if value is None else f"{100 * value:.1f}"


def model_table(evidence):
    lines = [
        r"\newcommand{\AuditModelTable}{%",
        r"\begin{tabular}{lrrrrrrll}\hline",
        r" & & & & & & & \multicolumn{2}{c}{Model minus persistence MAE}\\",
        r"Model & $L$ & Recall & Precision & Floor & Non-floor & MAE & Non-floor & Raw high risk"
        r"\\\hline",
    ]
    for population, title in POPULATIONS:
        rows = evidence["redraws"]["42"]["evaluations"][population]["models"]
        lines.append(rf"\multicolumn{{9}}{{l}}{{{title}}}\\")
        for key, label in MODELS.items():
            row = rows[key]
            paired = evidence["strata"][population][key]["mae_model_minus_persistence"]
            cells = [
                label,
                esa_loss(row),
                number(row["recall"]),
                number(row["precision"]),
                number(row["floor_mae"]),
                number(row["nonfloor_mae"]),
                number(row["mae"]),
            ]
            if key == "persistence":
                cells += ["--", "--"]
            else:
                cells += [signed_ci(paired["nonfloor"]), signed_ci(paired["high"])]
            lines.append(" & ".join(cells) + r"\\")
        lines[-1] += r"\hline"
    return [*lines, r"\end{tabular}}"]


def coverage_table(evidence):
    lines = [
        r"\newcommand{\AuditCoverageTable}{%",
        r"\begin{tabular}{lrrrrrrrrr}\hline",
        r" & \multicolumn{2}{c}{High-risk coverage} & \multicolumn{3}{c}{Category coverage}"
        r" & Review & Accepted & \multicolumn{2}{c}{Proxy cost}\\",
        r"Model & Marginal & Category & Floor & Non-floor low & All & \% & misses"
        r" & No review & Review\\\hline",
    ]
    for population, title in POPULATIONS:
        evaluation = evidence["redraws"]["42"]["evaluations"][population]
        lines.append(rf"\multicolumn{{10}}{{l}}{{{title}}}\\")
        for key, label in MODELS.items():
            sets = evaluation["intervals"][key]
            cover = sets["coverage"]
            cells = [
                label,
                *(percent(cover["high"][kind]["coverage"]) for kind in ("marginal", "mondrian")),
                *(
                    percent(cover[group]["mondrian"]["coverage"])
                    for group in ("floor", "nonfloor_low", "all")
                ),
                percent(sets["review_fraction"]),
                str(sets["accepted_false_reassurance"]),
                number(evaluation["models"][key]["decision_cost"]),
                number(sets["review_decision_cost"]),
            ]
            lines.append(" & ".join(cells) + r"\\")
        lines[-1] += r"\hline"
    return [*lines, r"\end{tabular}}"]


def validation_ties(redraw):
    """Candidates whose validation challenge loss equals the selected policy's."""
    chosen = next(
        c["validation"] for c in redraw["candidates"] if c["parameters"] == redraw["parameters"]
    )
    return sum(c["validation"]["esa_loss"] == chosen["esa_loss"] for c in redraw["candidates"])


def redraw_table(evidence):
    lines = [
        r"\newcommand{\AuditRedrawTable}{%",
        r"\begin{tabular}{lrrrrrrrrrl}\hline",
        r" & \multicolumn{3}{c}{Selection} & \multicolumn{2}{c}{$L$}"
        r" & \multicolumn{2}{c}{False high} & \multicolumn{2}{c}{Non-floor MAE}"
        r" & MAE difference\\",
        r"Seed & Threshold & Weight & Ties & P & G & P & G & P & G & G minus P\\\hline",
    ]
    for seed, redraw in evidence["redraws"].items():
        evaluation = redraw["evaluations"]["test"]
        rows = [evaluation["models"][key] for key in ("persistence", "decision_hurdle")]
        threshold, weight, _ = redraw["parameters"]
        paired = evaluation["paired_difference_model_minus_persistence"]["decision_hurdle"]
        gap = {"difference": rows[1]["mae"] - rows[0]["mae"], "ci95": paired["mae"]["ci95"]}
        cells = [
            seed,
            number(threshold, 2),
            number(weight, 2),
            str(validation_ties(redraw)),
            *(esa_loss(row) for row in rows),
            *(str(row["fp"]) for row in rows),
            *(number(row["nonfloor_mae"]) for row in rows),
            signed_ci(gap),
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def redraw_set_table(evidence):
    names = ("direct", "decision_hurdle")
    lines = [
        r"\newcommand{\AuditRedrawSetTable}{%",
        r"\begin{tabular}{lrr" + "rrrr" * len(names) + r"}\hline",
        r" & \multicolumn{2}{c}{High-risk events}"
        + "".join(rf" & \multicolumn{{4}}{{c}}{{{MODELS[name]}}}" for name in names)
        + r"\\",
        r"Seed & Calibration & Test"
        + r" & Marginal & Category & Review \% & Accepted misses" * len(names)
        + r"\\\hline",
    ]
    for seed, redraw in evidence["redraws"].items():
        intervals = redraw["evaluations"]["test"]["intervals"]
        first = intervals[names[0]]
        cells = [
            seed,
            str(first["category_quantiles"]["2"]["n"]),
            str(first["coverage"]["high"]["n"]),
        ]
        for name in names:
            sets = intervals[name]
            cells += [
                *(
                    percent(sets["coverage"]["high"][kind]["coverage"])
                    for kind in ("marginal", "mondrian")
                ),
                percent(sets["review_fraction"]),
                str(sets["accepted_false_reassurance"]),
            ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def simulation_table(evidence):
    mechanisms = {
        "clipping": "Clipping",
        "structural_atom": "Structural atom",
        "missing_update": "Missing update",
    }
    points = ("persistence", "direct", "mixture_mean", "old_hurdle", "decision_hurdle")
    lines = [
        r"\newcommand{\AuditSimulationTable}{%",
        r"\begin{tabular}{lrlrrrrrrrrrrrr}\hline",
        r" & & & \multicolumn{6}{c}{Mean MAE} & \multicolumn{5}{c}{Mean proxy cost} & Review\\",
        r"Mechanism & Mass & Drift & P & D & M & H & G & T & P & D & M & H & G & G, \%\\\hline",
    ]
    for key, group in evidence["simulation"].items():
        mechanism, mass, drift = key.split("/")
        models = group["models"]
        tobit = models.get("known_clipping_tobit")
        cells = [
            mechanisms[mechanism],
            mass.removeprefix("mass="),
            "yes" if drift == "drift=True" else "no",
            *(number(models[name]["mae_mean"]) for name in points),
            number(tobit and tobit["mae_mean"]),
            *(number(models[name]["mean_decision_cost"]) for name in points),
            percent(models["decision_hurdle"]["mean_review_fraction"]),
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def render_tex(budget, shift, evidence):
    lines = [
        "% Generated by scripts/render_audits.py; do not hand-edit.",
        f"% Input digest: {digest(budget, shift, evidence)}",
        *macros(budget, shift),
        *budget_table(budget),
        *shift_table(shift),
        *model_table(evidence),
        *coverage_table(evidence),
        *redraw_table(evidence),
        *redraw_set_table(evidence),
        *simulation_table(evidence),
    ]
    return "\n".join(lines) + "\n"


def draw_budget(ax, budget):
    official = budget["splits"]["official"]
    width = 0.27
    order = ("persistence", "combined", "direct")
    for i, percent in enumerate(BUDGETS):
        row = official["budgets"][percent]
        for j, name in enumerate(order):
            x, count = i + (j - 1) * width, row["rankings"][name]["captured"]
            ax.bar(
                x,
                count,
                width * 0.92,
                color=RANKING_COLORS[name],
                label=name.title() if i == 0 else None,
            )
            ax.text(x, count + 0.5, str(count), ha="center", va="bottom", color=INK, fontsize=7)
        ax.plot(
            [i - 1.5 * width, i + 1.5 * width],
            [row["random"]["expected_captured"]] * 2,
            color=INK,
            linewidth=1.4,
            label="Random expectation" if i == 0 else None,
        )
    misses = official["misses_before_review"]
    ax.axhline(misses, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(3.45, misses + 0.5, f"All {misses} misses", ha="right", va="bottom", color=MUTED)
    ax.set_xticks(
        range(len(BUDGETS)),
        [f"{p}%\n({official['budgets'][p]['reviews']})" for p in BUDGETS],
    )
    ax.set_xlabel("Review budget, share of all events (reviews)")
    ax.set_ylabel("Reported-high misses captured")
    ax.set_ylim(0, 39)
    ax.set_title("(a) Official events, fixed workload", loc="left")
    handles, names = ax.get_legend_handles_labels()
    ranked = sorted(zip(handles, names, strict=True), key=lambda item: item[1].startswith("Random"))
    ax.legend(*zip(*ranked, strict=True), loc="upper left", bbox_to_anchor=(0, 0.88))


def draw_shift(ax, shift):
    labels = {"esa_seed42_official": "Official", "esa_seed42_test": "Local, seed 42"}
    for key, color in SPLIT_COLORS.items():
        split = shift["splits"][key]
        mass = [row["atom_mass"] for row in split["curve"]]
        gaps = [row["guarded_minus"]["direct"] for row in split["curve"]]
        band = [gap["bootstrap"]["percentile_95"] for gap in gaps]
        low, high = zip(*band, strict=True)
        ax.fill_between(mass, low, high, color=color, alpha=0.16, linewidth=0)
        ax.plot(mass, [gap["difference"] for gap in gaps], color=color, linewidth=1.6)
        observed = split["observed_atom_mass"]
        ax.plot(
            observed,
            observed_row(split)["guarded_minus"]["direct"]["difference"],
            "o",
            color=color,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=4,
        )
        ax.plot(
            split["direct_vs_guarded_crossover"]["atom_mass"],
            0,
            "D",
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.4,
            markersize=5,
            zorder=4,
        )
        ax.plot([], [], color=color, linewidth=1.6, label=labels[key])
    ax.plot([], [], "o", color=MUTED, markersize=5, label="Observed mass")
    ax.plot([], [], "D", markerfacecolor="white", markeredgecolor=MUTED, markersize=5)
    ax.lines[-1].set_label("Crossover")
    ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
    ax.text(0.01, 0.2, "Direct has lower MAE", color=MUTED, va="bottom")
    ax.text(0.01, -0.25, "Guarded has lower MAE", color=MUTED, va="top")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Assumed atom mass at $-30$")
    ax.set_ylabel("Guarded minus direct MAE, log10(Pc)")
    ax.set_title("(b) Conditional errors held fixed", loc="left")
    ax.legend(loc="lower right")


def render_figure(budget, shift, path):
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.fontsize": 7,
        "legend.edgecolor": "white",
        "legend.framealpha": 1,
        "legend.borderpad": 0.2,
        "legend.handlelength": 1.4,
    }
    with matplotlib.rc_context():
        matplotlib.rcdefaults()  # ignore any user matplotlibrc
        matplotlib.rcParams.update(style)
        figure = Figure(figsize=(6.8, 3.0), dpi=300, layout="constrained")
        FigureCanvasAgg(figure)
        left, right = figure.subplots(1, 2)
        draw_budget(left, budget)
        draw_shift(right, shift)
        # Software=None drops the library version string from the file.
        figure.savefig(path, metadata={"Software": None, "Source": digest(budget, shift)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--budget", type=Path, default=BUDGET)
    parser.add_argument("--shift", type=Path, default=SHIFT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args(argv)
    budget, shift = load(args.budget), load(args.shift)
    text = render_tex(budget, shift, load_evidence(args.evidence))
    args.tex.write_text(text, encoding="utf-8", newline="\n")
    render_figure(budget, shift, args.figure)
    print(f"wrote {args.tex}")
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
