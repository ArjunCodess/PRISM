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
ra = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ra)

BUDGET, SHIFT = ra.load(ra.BUDGET), ra.load(ra.SHIFT)
ARRAYS = {
    key: ROOT / f"ml/artifacts/fmts_review/{shift_key}_predictions.npz"
    for _, key, shift_key in ra.SPLITS
}


def macro_values(text):
    return dict(re.findall(r"^\\newcommand\{\\Audit(\w+)\}\{([^{}%]*)\}$", text, re.M))


def midranks(values):
    return np.array([(values < v).sum() + (values <= v).sum() + 1 for v in values])


def test_tracked_tex_matches_the_reports():
    assert ra.TEX.read_text(encoding="utf-8") == ra.render_tex(BUDGET, SHIFT)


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
    for name in ("main.tex", "supplement.tex"):
        text = (ROOT / "paper" / name).read_text(encoding="utf-8")
        assert text.count(r"\input{audit_results}") == 1
        used = set(re.findall(r"\\(Audit[A-Za-z]+)", text))
        assert used and used <= set(defined)
    assert "review-sensitivity.png" in (ROOT / "paper/main.tex").read_text(encoding="utf-8")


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
    paper = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    assert r"Direct regression has the lower official MAE above mass $\AuditOfficialCross$" in paper


@pytest.mark.parametrize("population", ["test", "official"])
def test_interval_note_in_supplement(population):
    """Main-text and table intervals share resamples and differ only in how mass is treated."""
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
    assert f"[{low:.3f},{high:.3f}]" in (ROOT / "paper/main.tex").read_text(encoding="utf-8")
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
