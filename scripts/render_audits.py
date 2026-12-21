"""Render the workload and prevalence audits as LaTeX macros, tables and one figure.

Reads experiments/review_budget.json and experiments/atom_shift.json only. Nothing is
refitted, resampled or drawn at random here, so equal inputs give equal outputs.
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
TEX = ROOT / "paper/audit_results.tex"
FIGURE = ROOT / "docs/figures/review-sensitivity.png"

SEEDS = (42, 43, 44, 45, 46)
# (label, key in review_budget.json, key in atom_shift.json)
SPLITS = [(f"Seed {s}", f"redraw_seed{s}", f"esa_seed{s}_test") for s in SEEDS]
SPLITS.append(("Official", "official", "esa_seed42_official"))
BUDGETS = ("1", "5", "10", "20")
RANKINGS = ("combined", "persistence", "direct")
COMPARATORS = ("direct", "persistence", "old_hurdle")

INK, MUTED, GRID = "#191919", "#5f5f5f", "#e4e4e4"
RANKING_COLORS = {"persistence": "#257de0", "combined": "#f47230", "direct": "#00b894"}
SPLIT_COLORS = {"esa_seed42_official": "#6a4ce2", "esa_seed42_test": "#008a17"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(budget, shift):
    """SHA-256 of the parsed inputs, so line endings do not matter."""
    text = json.dumps([budget, shift], sort_keys=True, separators=(",", ":"))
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


def render_tex(budget, shift):
    lines = [
        "% Generated by scripts/render_audits.py; do not hand-edit.",
        f"% Input digest: {digest(budget, shift)}",
        *macros(budget, shift),
        *budget_table(budget),
        *shift_table(shift),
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
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args(argv)
    budget, shift = load(args.budget), load(args.shift)
    args.tex.write_text(render_tex(budget, shift), encoding="utf-8", newline="\n")
    render_figure(budget, shift, args.figure)
    print(f"wrote {args.tex}")
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
