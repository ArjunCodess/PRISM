"""Rendered Round 2 text and figures must follow the reports, and the prose must stay true."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import selector as s
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import render_round2 as rr

REPORTS = [rr.load(path) for path in (rr.FLOOR, rr.SELECTOR, rr.REFIT)]
FLOOR, SELECTOR, REFIT = (
    read(report)
    for read, report in zip(
        (rr.floor_inputs, rr.selector_inputs, rr.refit_inputs), REPORTS, strict=True
    )
)
TEXT = rr.TEX.read_text(encoding="utf-8")
VALUES = dict(re.findall(r"^\\newcommand\{\\Round(\w+)\}\{([^{}%]*)\}$", TEXT, re.M))
POOLED, RUNS = SELECTOR["pooled"], SELECTOR["runs"]
ROTATIONS = [run for name, run in RUNS.items() if name.startswith("ID")]


def paper(name="main.tex"):
    return " ".join((ROOT / "paper" / name).read_text(encoding="utf-8").split())


def test_tracked_outputs_were_rendered_from_the_reports():
    assert TEXT == rr.render_tex(FLOOR, SELECTOR, REFIT)
    for path, source in ((rr.FLOOR_FIGURE, FLOOR), (rr.SELECTOR_FIGURE, SELECTOR)):
        with Image.open(path) as image:
            assert image.info["Source"] == rr.digest(source)
            assert "Software" not in image.info
            assert image.width >= 2000


def test_cli_is_deterministic_and_ignores_line_endings_and_run_metadata(tmp_path):
    outputs = []
    for name, newline in (("a", "\n"), ("b", "\r\n")):
        folder, args = tmp_path / name, []
        folder.mkdir()
        for key, report in zip(("floor", "selector", "refit"), REPORTS, strict=True):
            path = folder / f"{key}.json"
            extra = {"commands": name, "platform": name}
            path.write_text(json.dumps({**report, **extra}, indent=2), newline=newline)
            args += [f"--{key}", str(path)]
        files = [folder / file for file in ("out.tex", "floor.png", "selector.png")]
        for flag, path in zip(("--tex", "--floor-figure", "--selector-figure"), files, strict=True):
            args += [flag, str(path)]
        rr.main(args)
        outputs.append([path.read_bytes() for path in files])
    assert outputs[0] == outputs[1]
    assert outputs[0][0] == TEXT.encode()


def test_macros_are_defined_once_and_all_are_used():
    defined = re.findall(r"\\newcommand\{\\(Round\w+)\}", TEXT)
    assert len(defined) == len(set(defined))
    used = set()
    for name in ("main.tex", "supplement.tex"):
        assert paper(name).count(r"\input{round2_results}") == 1
        used |= set(re.findall(r"\\(Round[A-Za-z0-9]+)", paper(name)))
    assert used == set(defined)
    for path in (rr.FLOOR_FIGURE, rr.SELECTOR_FIGURE):
        assert paper().count(path.name) == 1


def test_supplement_tables_keep_the_numbers_used_in_the_paper():
    labels = re.findall(r"\\label\{(tab:\w+)\}", paper("supplement.tex"))
    expected = ["floor", "floorerror", "selector", "selectorruns", "ablation"]
    assert labels[7:] == [f"tab:{name}" for name in expected]


def test_floor_statements():
    raw = FLOOR["tables"]["zenodo_raw"]
    assert 0 < float(VALUES["AtomAboveValue"]) + 30 < 0.001
    for table in FLOOR["tables"].values():
        assert table["tolerance"] == 0.1
        assert all(rr.flagged(sets, 0.1) == 0 for sets in table["sets"].values())
    for key in ("final_message_per_event", "random_message_per_event"):
        assert rr.flagged(raw["sets"][key], 0) == 0
    assert rr.flagged(FLOOR["tables"][list(rr.TABLES)[2]]["sets"]["all_messages"], 0) == 0
    # Every atom row is in the band where the implied risk is reconstructed worst.
    counts = [raw["scaling"]["scaling_band_counts"][band]["atom"] for band in rr.BANDS]
    assert counts == [0, 0, 0, raw["counts"]["atom_rows"]]
    within = [
        raw["reconstruction"]["by_scaling_band"]["implied"][b]["within"]["0.1"] for b in rr.BANDS
    ]
    assert min(within) == within[-1]
    # Counts printed in the figure and in Section 2.
    assert f"has {VALUES['RawAtoms']} of {raw['counts']['rows']:,} message rows" in paper()
    for phrase in (
        "come from \\RoundRawAtomEvents{} events, so they are not independent",
        "conditional on that model",
        "It assigns no confidence levels",
        "chosen after the archive had been inspected",
        "it is not a replication",
        "no released field can exclude it",
    ):
        assert phrase in paper()


def abstract():
    return paper().split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]


def test_abstract_states_dependence_exceptions_and_reconstruction_error():
    for macro in ("RawAtomEvents", "Exceptions", "ExceptionEvents", "TopWithin"):
        assert rf"\Round{macro}{{}}" in abstract()
    raw = FLOOR["tables"]["zenodo_raw"]
    assert raw["counts"]["events_with_an_atom_message"] < raw["counts"]["atom_rows"]
    assert "switch" not in paper().lower()
    assert "switch" not in rr.draw_step.__code__.co_consts.__repr__().lower()


def test_band_and_residual_scenarios_are_not_bounds():
    raw = FLOOR["tables"]["zenodo_raw"]
    band, top = raw["band"], raw["reconstruction"]["by_scaling_band"]["implied"][rr.BANDS[-1]]
    # The band is the atom's own band: its other rows are the non-atom rows of the last band.
    assert band["atoms"] == raw["counts"]["atom_rows"]
    assert band["rows"] - band["atoms"] == top["rows"] == raw["residual"]["rows"]
    assert band["non_atom_detected"] <= band["rows"] - band["atoms"]
    detected = band["non_atom_detected"] / band["rows"]
    assert raw["band_detection"]["all_messages"] == pytest.approx(detected, abs=1e-9)
    shares = [raw["residual"]["shares"][s] for s in ("0.5", "1", "5")]
    assert shares == sorted(shares)
    assert "rest on different assumptions, and neither is a bound" in paper()
    assert "nearly circular" in paper() and "nearly circular" in paper("supplement.tex")
    assert "not bounds" in paper("supplement.tex")


def test_event_level_checks_are_reported_beside_message_counts():
    closer = FLOOR["tables"]["zenodo_raw"]["closer"]
    assert len({entry["of"] for entry in closer.values()}) == 3
    for macro in ("CloserFinal", "CloserRandom", "DetectFinal", "DetectRandom"):
        assert rf"\Round{macro}" in paper()


def test_atom_in_a_second_scaling_band_is_refused():
    part = {
        "columns": ["k_band", "baseline_detection_share"],
        "rows": [[rr.BANDS[-1], 0.1], [rr.BANDS[-2], 0.1]],
    }
    with pytest.raises(ValueError, match="one scaling band"):
        rr.detection_within_band(part)


def test_selector_result_is_reported_as_negative():
    assert POOLED["decision"]["improvement_claimed"] is False
    assert SELECTOR["implied"]["decision"]["improvement_claimed"] is False
    contrasts = POOLED["contrasts"]["hard_selector"]
    for name in ("constant_blend", "safeguarded_direct", "global_selection"):
        assert contrasts[name] == contrasts["constant_blend"]
        low, high = contrasts[name]["mae"]["ci95"]
        assert low < 0 < high
    fourth = RUNS["ID rotation 4"]["hard_selector_minus"]["constant_blend"]["mae"]
    third = RUNS["ID rotation 3"]["hard_selector_minus"]["constant_blend"]["mae"]
    assert fourth["ci95"][0] > 0
    assert third["difference"] == 0 and third["ci95"] == [0, 0]
    for name in ("F10 low to high", "F10 high to low", "Official transfer"):
        low, high = RUNS[name]["hard_selector_minus"]["constant_blend"]["mae"]["ci95"]
        assert low < 0 < high
    assert "no demonstrated gain" in paper() and "no demonstrated advantage" in paper()
    assert "no demonstrated gain over using no gate" in abstract()


def test_wording_the_review_ruled_out_is_gone():
    texts = [paper(), paper("supplement.tex"), (ROOT / "README.md").read_text(encoding="utf-8")]
    texts += [path.read_text(encoding="utf-8") for path in (ROOT / "docs").glob("*.md")]
    for text in texts:
        flat = " ".join(text.split()).lower()
        assert "random folds" not in flat
        assert "carries signal" not in flat


def test_id_order_diagnostic_is_descriptive():
    order = SELECTOR["order"]
    assert order["events"] == POOLED["test"]["events"]
    for entry in order["variables"].values():
        assert abs(entry["trend"]) < 0.05 and abs(entry["lag"]) < 0.05
    assert "cannot show that events are unrelated" in paper()
    assert "permutation_p" not in TEXT


def test_pooled_shuffle_summary():
    shuffle = SELECTOR["shuffle"]
    assert shuffle["repeats"] == 200
    retained = POOLED["ablations"]["shuffled_probability"]["mae"]
    assert shuffle["first_repeat_mae"] == retained
    assert shuffle["range"][0] <= shuffle["mean_mae"] <= shuffle["range"][1]
    assert shuffle["hard_selector_mae"] == POOLED["policies"]["hard_selector"]["mae"]
    # Every repeat is worse than the hard selector; that is all the text claims.
    assert shuffle["hard_selector_minus_shuffled"]["range"][1] < 0
    assert "It does not show that gating helps" in paper()


def test_collapse_and_high_risk_statements():
    for run in ROTATIONS:
        assert run["choices"]["constant_blend"] == 1
        assert run["choices"]["global_selection"] == "safeguarded_direct"
    for name, run in RUNS.items():
        same = ["constant_blend", "global_selection", "last_atom_selector"]
        if name != "F10 low to high":
            same.append("scaling_selector")
        for key in same:
            assert run["policies"][key] == run["policies"]["safeguarded_direct"], (name, key)
        assert run["fitted"]["guarded_keeps_persistence_high"] is (name != "ID rotation 4")
    shift = RUNS["F10 low to high"]["policies"]
    assert shift["scaling_selector"] != shift["safeguarded_direct"]

    policies = POOLED["policies"]
    persistence, guarded = policies["persistence"], policies["guarded"]
    assert guarded["tp"] < persistence["tp"] and guarded["fp"] < persistence["fp"]
    assert guarded["esa_loss"] > persistence["esa_loss"]
    assert guarded["unreviewed_cost"] > persistence["unreviewed_cost"]
    for name in s.SAFEGUARDED:
        for key in ("tp", "fp", "esa_loss", "unreviewed_cost"):
            assert policies[name][key] == guarded[key]
    # The whole pooled recall gap is rotation 4's.
    last = RUNS["ID rotation 4"]["policies"]
    assert persistence["tp"] - guarded["tp"] == last["persistence"]["tp"] - last["guarded"]["tp"]
    rest = [run["policies"] for run in ROTATIONS[:4]]
    for name in ("persistence", "guarded"):
        assert sum(run[name]["tp"] for run in rest) == int(VALUES["RestGuardedHits"])
    assert "The recall gap comes entirely from rotation 4" in paper()
    for name in ("main.tex", "supplement.tex"):
        assert r"$(20\,\mathrm{FN}+\mathrm{FP})/n$" in paper(name)


def test_flux_blocks_report_absolute_errors_and_positive_counts():
    pooled = POOLED["policies"]
    up, down = (RUNS[rr.FLUX[key]] for key in ("low_to_high", "high_to_low"))
    for name in ("persistence", "safeguarded_direct", "hard_selector"):
        assert up["policies"][name]["mae"] > pooled[name]["mae"]
    for run in (up, down):
        assert run["test"]["high_events"] < 20
        assert run["policies"]["persistence"]["tp"] == run["policies"]["guarded"]["tp"]
    assert down["policies"]["persistence"]["esa_loss"] == down["policies"]["guarded"]["esa_loss"]
    for macro in ("ShiftUpHardMAE", "ShiftUpPersistMAE", "ShiftUpHigh", "ShiftDownHigh"):
        assert rf"\Round{macro}" in paper()


def test_ablation_statements():
    ablations = POOLED["ablations"]
    assert ablations["shuffled_probability"]["hard_selector_minus"]["mae"]["ci95"][1] < 0
    assert ablations["uncalibrated_probability"]["hard_selector_minus"]["mae"]["ci95"][0] > 0
    assert POOLED["atom_brier"]["calibrated"] < POOLED["atom_brier"]["uncalibrated"]
    implied = SELECTOR["implied"]["id_blocks"]
    low, high = implied["hard_selector"]["mae"]["ci95"]
    assert low < 0 < high and implied["guarded"]["mae"]["ci95"][0] > 0


def test_pooled_numbers_recomputed_from_the_saved_arrays():
    """Uses the recorded choices, but none of the report's scores."""
    y, forecasts = [], {name: [] for name in rr.POLICIES}
    for i, run in enumerate(ROTATIONS):
        rows = s.load_run(f"id_rotation{i}")[0]["test"]
        y.append(rows["y"])
        for name, forecast in s.apply_policies(rows, run["choices"]).items():
            forecasts[name].append(forecast)
    y = np.concatenate(y)
    atom, high = np.isclose(y, -30), y >= -6
    assert (f"{len(y):,}", str(high.sum())) == (VALUES["Events"], VALUES["High"])
    body = TEXT.split(r"\RoundPolicyTable}", 1)[1].split(r"\end{tabular}", 1)[0]
    cells = {
        row[0].strip(): [cell.strip() for cell in row[1:]]
        for row in (line.split("&") for line in body.splitlines())
    }
    for name, label in rr.POLICIES.items():
        forecast = np.concatenate(forecasts[name])
        error, called = np.abs(y - forecast), forecast >= -6
        hits = (called & high).sum()
        false, missed = (called & ~high).sum(), (~called & high).sum()
        squared = (y[high] - np.maximum(forecast[high], -6.001)) ** 2
        f2 = 5 * hits / (5 * hits + 4 * missed + false)
        assert cells[label][:7] == [
            *(f"{error[mask].mean():.3f}" for mask in (slice(None), atom, ~atom)),
            f"{squared.mean() / f2:.3f}" if hits else r"$\infty$",
            str(hits),
            str(false),
            f"{(20 * missed + false) / len(y):.3f}",
        ]


def test_refit_claim_is_limited_to_windows():
    assert REPORTS[2]["platform"].startswith("Windows") and REFIT["errors"] == []
    assert REFIT["levels"] == {"byte-identical": REFIT["expected_archives"]}
    assert REFIT["compared_archives"] == REFIT["expected_archives"]
    assert "It is not independent replication" in paper()
    if not (ROOT / "experiments/refit_linux.json").exists():
        assert r"\textbf{TODO, not run:} the Linux refit" in paper()
        assert "TODO, not run: the Linux refit" in paper("supplement.tex")


@pytest.mark.parametrize(
    ("value", "text"), [(0.0, "0.000"), (-0.0001, "0.000"), (0.02, "+0.020"), (-0.1, "-0.100")]
)
def test_signed_never_prints_a_signed_zero(value, text):
    assert rr.signed(value) == text
