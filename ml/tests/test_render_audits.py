"""Rendered audit text and figure must follow the reports, and the reports the saved arrays."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("render_audits", ROOT / "scripts/render_audits.py")
if SPEC is None or SPEC.loader is None:
    raise ImportError("Cannot load scripts/render_audits.py")
ra = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ra)

BUDGET, SHIFT, EVIDENCE = ra.load(ra.BUDGET), ra.load(ra.SHIFT), ra.load_evidence()
ARRAYS = {
    key: ROOT / f"ml/artifacts/fmts_review/{shift_key}_predictions.npz"
    for _, key, shift_key in ra.SPLITS
}


def macro_values(text):
    return dict(re.findall(r"^\\newcommand\{\\Audit(\w+)\}\{([^{}%]*)\}$", text, re.M))


def midranks(values):
    return np.array([(values < v).sum() + (values <= v).sum() + 1 for v in values])


def test_tracked_tex_matches_the_reports():
    assert ra.TEX.read_text(encoding="utf-8") == ra.render_tex(BUDGET, SHIFT, EVIDENCE)


def test_tracked_figure_was_drawn_from_the_reports():
    with Image.open(ra.FIGURE) as image:
        assert image.info["Source"] == ra.digest(BUDGET, SHIFT)
        assert "Software" not in image.info
        assert image.width >= 2000


def test_cli_is_deterministic_and_ignores_line_endings(tmp_path):
    outputs = []
    for name, newline in (("a", "\n"), ("b", "\r\n")):
        folder = tmp_path / name
        folder.mkdir()
        for source, report in (("budget", BUDGET), ("shift", SHIFT)):
            (folder / f"{source}.json").write_text(json.dumps(report, indent=2), newline=newline)
        ra.main(
            [
                *("--budget", str(folder / "budget.json"), "--shift", str(folder / "shift.json")),
                *("--tex", str(folder / "out.tex"), "--figure", str(folder / "out.png")),
            ]
        )
        outputs.append([(folder / f).read_bytes() for f in ("out.tex", "out.png")])
    assert outputs[0] == outputs[1]
    assert b"\r" not in outputs[0][0]


@pytest.mark.parametrize("key", ARRAYS)
def test_capture_counts_recomputed_from_arrays(key):
    with np.load(ARRAYS[key], allow_pickle=False) as data:
        low = data["decision_hurdle"] < -6
        miss = data["y"][low] >= -6
        ids = data["event_id"][low]
        ranks = {name: midranks(data[name][low]) for name in ("persistence", "direct")}
        events = len(low)
    ranks["combined"] = ranks["persistence"] + ranks["direct"]
    split = BUDGET["splits"][key]
    assert (split["guarded_low_calls"], split["misses_before_review"]) == (low.sum(), miss.sum())
    for percent in ra.BUDGETS:
        reviews = events * int(percent) // 100
        row = split["budgets"][percent]
        assert row["reviews"] == reviews
        assert row["random"]["expected_captured"] == pytest.approx(reviews * miss.mean())
        for name, score in ranks.items():
            chosen = sorted(range(len(ids)), key=lambda i: (-score[i], ids[i]))[:reviews]
            assert row["rankings"][name]["captured"] == miss[chosen].sum()
            assert row["rankings"][name]["residual_misses"] == miss.sum() - miss[chosen].sum()


@pytest.mark.parametrize(("_", "key", "shift_key"), ra.SPLITS)
def test_crossover_recomputed_from_arrays(_, key, shift_key):
    with np.load(ARRAYS[key], allow_pickle=False) as data:
        atom = np.isclose(data["y"], -30)
        gap = np.abs(data["y"] - data["decision_hurdle"]) - np.abs(data["y"] - data["direct"])
    split = SHIFT["splits"][shift_key]
    root = split["direct_vs_guarded_crossover"]
    mass = root["atom_mass"]
    assert mass * gap[atom].mean() + (1 - mass) * gap[~atom].mean() == pytest.approx(0, abs=1e-9)
    assert split["observed_atom_mass"] == pytest.approx(atom.mean())
    observed = ra.observed_row(split)["guarded_minus"]["direct"]["difference"]
    assert observed == pytest.approx(gap.mean())
    # Same event resamples as the report, written as a plain loop.
    rng, roots = np.random.default_rng(42), []
    for _draw in range(1000):
        rows = rng.integers(len(gap), size=len(gap))
        a, b = gap[rows][atom[rows]].mean(), gap[rows][~atom[rows]].mean()
        roots.append(b / (b - a))
    assert root["bootstrap_atom_mass"]["percentile_95"] == pytest.approx(
        np.quantile(roots, [0.025, 0.975])
    )


def test_macros_are_defined_once_and_every_use_resolves():
    tex = ra.TEX.read_text(encoding="utf-8")
    defined = re.findall(r"\\newcommand\{\\(Audit\w+)\}", tex)
    assert len(defined) == len(set(defined))
    # The workload and prevalence audits moved to the supplement in round 4.
    for name in ("supplement.tex", "workshop4.tex", "main.tex"):
        text = (ROOT / "paper" / name).read_text(encoding="utf-8")
        used = set(re.findall(r"\\(Audit[A-Za-z]+)", text))
        assert text.count(r"\input{audit_results}") == 1 or not used
        assert used <= set(defined)
        assert used or name != "supplement.tex"
    assert "review-sensitivity.png" in (ROOT / "paper/supplement.tex").read_text(encoding="utf-8")


def test_focal_macros():
    values = macro_values(ra.TEX.read_text(encoding="utf-8"))
    focal = BUDGET["splits"]["official"]["budgets"]["10"]["rankings"]
    for name in ra.RANKINGS:
        assert int(values[f"Focal{name.title()}"]) == focal[name]["captured"]
        assert int(values[f"Focal{name.title()}Residual"]) == focal[name]["residual_misses"]


def test_statements_written_as_prose_hold():
    """Wording in the manuscript that is not a macro."""
    official = BUDGET["splits"]["official"]["budgets"]
    captured = {n: r["captured"] for n, r in official["10"]["rankings"].items()}
    assert captured["persistence"] - captured["combined"] == 1
    twenty = {n: r["captured"] for n, r in official["20"]["rankings"].items()}
    assert twenty["combined"] > twenty["direct"] > twenty["persistence"]
    redraws = [BUDGET["splits"][key]["misses_before_review"] for _, key, _ in ra.SPLITS[:-1]]
    assert (min(redraws), max(redraws)) == (2, 4)
    for split in BUDGET["splits"].values():
        for row in split["budgets"].values():
            for result in row["rankings"].values():
                ties = result["tie_break_captures"]
                assert ties["min"] == ties["max"] == result["captured"]

    assert SHIFT["bootstrap"]["seed_per_split"] == 42
    for split in SHIFT["splits"].values():
        root = split["direct_vs_guarded_crossover"]
        assert root["bootstrap_status_counts"] == {"interior_crossover": 1000}
        assert root["bootstrap_atom_mass"]["percentile_95"][1] < split["observed_atom_mass"]
        assert all(r["guarded_minus"]["persistence"]["difference"] < 0 for r in split["curve"])
    local, transfer = (
        SHIFT["splits"][key]["direct_vs_guarded_crossover"]["bootstrap_atom_mass"]["percentile_95"]
        for key in ("esa_seed42_test", "esa_seed42_official")
    )
    assert local[1] < transfer[0]


def table_rows(name):
    """Body rows of a generated table, as lists of cell text."""
    text = ra.TEX.read_text(encoding="utf-8")
    body = text.split(rf"\newcommand{{\{name}}}", 1)[1].split(r"\end{tabular}", 1)[0]
    return [
        [cell.strip() for cell in line.replace(r"\hline", "").removesuffix(r"\\").split("&")]
        for line in body.splitlines()
    ]


def paper_text(name):
    return " ".join((ROOT / "paper" / name).read_text(encoding="utf-8").split())


@pytest.mark.parametrize("seed", ra.SEEDS)
def test_redraw_tables_recomputed_from_arrays(seed):
    with np.load(ARRAYS[f"redraw_seed{seed}"], allow_pickle=False) as data:
        y, high = data["y"], data["y"] >= -6
        persistence, guarded = data["persistence"], data["decision_hurdle"]
        false_high = [int((pred[~high] >= -6).sum()) for pred in (persistence, guarded)]
        nonfloor = ~np.isclose(y, -30)
        errors = [np.abs(y - pred)[nonfloor].mean() for pred in (persistence, guarded)]
        covered = data["direct_set_high_lo"] <= y
        covered &= y <= data["direct_set_high_hi"]
        review = data["direct_set_review"]
        missed = int((high & ~review & (data["direct"] < -6)).sum())
    row = next(r for r in table_rows("AuditRedrawTable") if r[0] == str(seed))
    assert row[6:8] == [str(count) for count in false_high]
    assert row[8:10] == [f"{error:.3f}" for error in errors]
    row = next(r for r in table_rows("AuditRedrawSetTable") if r[0] == str(seed))
    assert row[2] == str(high.sum())
    assert row[4:7] == [
        f"{100 * covered[high].mean():.1f}",
        f"{100 * review.mean():.1f}",
        str(missed),
    ]


def test_selection_and_redraw_statements():
    paper = paper_text("supplement.tex")
    ties, losses = [], {}
    for seed, redraw in EVIDENCE["redraws"].items():
        chosen, unchanged = (
            next(c["validation"] for c in redraw["candidates"] if c["parameters"] == parameters)
            for parameters in (redraw["parameters"], [0.05, 0.0, False])  # weight 0 is persistence
        )
        assert chosen["esa_loss"] == unchanged["esa_loss"]
        assert chosen["decision_cost"] == unchanged["decision_cost"]
        assert chosen["nonfloor_mae"] < unchanged["nonfloor_mae"]
        assert redraw["parameters"][2] is True and len(redraw["candidates"]) == 70
        ties.append(ra.validation_ties(redraw))
        models = redraw["evaluations"]["test"]["models"]
        p, g = models["persistence"], models["decision_hurdle"]
        assert g["nonfloor_mae"] < p["nonfloor_mae"] and g["recall"] == p["recall"]
        paired = redraw["evaluations"]["test"]["paired_difference_model_minus_persistence"]
        assert paired["decision_hurdle"]["mae"]["ci95"][1] < 0
        if g["esa_loss"] != p["esa_loss"]:
            assert g["esa_loss"] > p["esa_loss"] and g["fp"] == p["fp"] + 1
            losses[seed] = f"from {p['esa_loss']:.3f} to {g['esa_loss']:.3f}"
    assert f"{min(ties)} to {max(ties)} of the 70 candidates" in paper
    assert set(losses) == {"44", "45"}
    assert f"{losses['44']} and {losses['45']}" in paper

    with np.load(ARRAYS["redraw_seed44"], allow_pickle=False) as data:
        nonfloor = ~np.isclose(data["y"], -30)
        gap = np.abs(data["y"] - data["decision_hurdle"]) - np.abs(data["y"] - data["persistence"])
    gap, rng = gap[nonfloor], np.random.default_rng(42)
    means = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(1000)]
    low, high = np.quantile(means, [0.025, 0.975])
    assert f"$[{low:.3f},{high:.3f}]$ includes zero" in paper


def test_category_set_statements():
    paper = paper_text("supplement.tex")
    models = EVIDENCE["redraws"]["42"]["evaluations"]["official"]["intervals"]
    cost = {name: sets["review_decision_cost"] for name, sets in models.items()}
    assert min(cost, key=cost.__getitem__) == "direct"
    assert cost["persistence"] < cost["decision_hurdle"]
    p, d, g = (models[name] for name in ("persistence", "direct", "decision_hurdle"))
    assert p["accepted_false_reassurance"] == g["accepted_false_reassurance"] == 9
    assert d["accepted_false_reassurance"] == 5
    assert (
        rf"review {100 * p['review_fraction']:.1f}\%, also accept nine misses, "
        f"and cost {p['review_decision_cost']:.3f}"
    ) in paper
    assert (
        rf"review {100 * d['review_fraction']:.1f}\%, accept five, "
        f"and cost {d['review_decision_cost']:.3f}"
    ) in paper
    high = g["coverage"]["high"]
    assert (
        rf"falls from {100 * high['marginal']['coverage']:.1f}\% with marginal bands "
        rf"to {100 * high['mondrian']['coverage']:.1f}\%"
    ) in paper
    counts = []
    for redraw in EVIDENCE["redraws"].values():
        n = redraw["evaluations"]["test"]["intervals"]["direct"]["category_quantiles"]["2"]["n"]
        assert int(np.ceil((n + 1) * 0.9)) == n  # the radius is the largest calibration error
        counts.append(n)
    assert (min(counts), max(counts)) == (9, 15)


def test_simulation_statements():
    paper, groups = paper_text("supplement.tex"), EVIDENCE["simulation"]
    models = groups["clipping/mass=0.2/drift=False"]["models"]
    guarded, direct = (models[k]["mae_mean"] for k in ("decision_hurdle", "direct"))
    assert f"its mean MAE is {guarded:.3f} against {direct:.3f}" in paper
    for mass in ("0.2", "0.8"):
        models = groups[f"structural_atom/mass={mass}/drift=True"]["models"]
        p, g = (models[k]["mean_decision_cost"] for k in ("persistence", "decision_hurdle"))
        assert p < g and f"{p:.3f} against {g:.3f} at mass {mass}" in paper
    for path in (ROOT / "ml/artifacts/fmts_review").glob("sim_clipping_*.json"):
        intervals = json.loads(path.read_text())["evaluations"]["test"]["intervals"]
        for sets in intervals.values():
            assert sets["category_quantiles"]["2"]["n"] <= 4
            assert sets["review_fraction"] == 1


def test_supplement_table_numbers_used_in_the_paper():
    labels = re.findall(r"\\label\{(tab:\w+)\}", paper_text("supplement.tex"))
    assert labels[:5] == ["tab:models", "tab:coverage", "tab:redraws", "tab:redrawsets", "tab:sims"]


def test_crossover_direction_in_docs():
    split = SHIFT["splits"]["esa_seed42_official"]
    mass = split["direct_vs_guarded_crossover"]["atom_mass"]
    for row in split["curve"]:
        assert (row["guarded_minus"]["direct"]["difference"] < 0) == (row["atom_mass"] < mass)
    observed = split["observed_atom_mass"]
    gap = ra.observed_row(split)["guarded_minus"]["direct"]["difference"]
    assert observed > mass and gap > 0

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    below = "guarded forecast has lower official MAE than direct below a \u221230 atom mass of"
    assert f"{below} {mass:.1%}" in readme
    assert "and direct has lower MAE above it" in readme
    record = (ROOT / "docs/FMTS_VALIDATION.md").read_text(encoding="utf-8")
    assert (
        f"crossover is {mass:.1%} atom mass, with guarded MAE lower below that point "
        "and direct MAE lower above it"
    ) in record
    for text in (readme, record):
        assert f"{observed:.1%}" in text
        assert f"guarded minus direct MAE is {gap:+.3f}" in text
    paper = (ROOT / "paper/supplement.tex").read_text(encoding="utf-8")
    assert r"Direct regression has the lower official MAE above mass $\AuditOfficialCross$" in paper


@pytest.mark.parametrize("population", ["test", "official"])
def test_interval_note_in_supplement(population):
    """Text and table intervals share resamples and differ only in how mass is treated."""
    shift_key = f"esa_seed42_{population}"
    with np.load(ROOT / f"ml/artifacts/fmts_review/{shift_key}_predictions.npz") as data:
        atom = np.isclose(data["y"], -30)
        gap = np.abs(data["y"] - data["decision_hurdle"]) - np.abs(data["y"] - data["persistence"])
    rng, varying, fixed, mass = np.random.default_rng(42), [], [], atom.mean()
    for _draw in range(1000):
        rows = rng.integers(len(gap), size=len(gap))
        a, b = gap[rows][atom[rows]].mean(), gap[rows][~atom[rows]].mean()
        varying.append(gap[rows].mean())
        fixed.append(mass * a + (1 - mass) * b)
    low, high = np.quantile(varying, [0.025, 0.975])
    assert f"[{low:.3f},{high:.3f}]" in (ROOT / "paper/supplement.tex").read_text(encoding="utf-8")
    table = ra.observed_row(SHIFT["splits"][shift_key])["guarded_minus"]["persistence"]
    assert table["bootstrap"]["percentile_95"] == pytest.approx(np.quantile(fixed, [0.025, 0.975]))
    note = (ROOT / "paper/supplement.tex").read_text(encoding="utf-8")
    assert "Both use the same 1,000 resamples" in note


@pytest.mark.parametrize(
    ("value", "text"),
    [(1.0, "1"), (0.19590, "0.196"), (0.001, "0.001"), (1.68e-11, r"1.7\times10^{-11}")],
)
def test_probability_format(value, text):
    assert ra.probability(value) == text


def test_undefined_interval_is_not_printed_as_a_number():
    assert ra.bounds({"percentile_95": None}) == "[--]"
