"""Rendered Round 2 text and figures must follow the reports, and the prose must stay true."""

import hashlib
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

# The Linux report is required evidence: a missing file fails the whole module, never a skip.
REPORTS = [rr.load(path) for path in (rr.FLOOR, rr.SELECTOR, rr.REFIT, rr.LINUX, rr.SENSITIVITY)]
FLOOR, SELECTOR, REFIT, LINUX, SENSITIVITY = (
    read(report)
    for read, report in zip(
        (
            rr.floor_inputs,
            rr.selector_inputs,
            rr.refit_inputs,
            rr.linux_inputs,
            rr.sensitivity_inputs,
        ),
        REPORTS,
        strict=True,
    )
)
WINDOWS_REPORT, LINUX_REPORT, SENS_REPORT = REPORTS[2], REPORTS[3], REPORTS[4]
# SHA-256 of the report as downloaded from GitHub Actions run 51012691381 (artifact
# linux-refit-comparison). The file must never be edited, so any change fails the test below.
LINUX_SHA256 = "402b9a21d52baa5ffb529bb3efb31b69687fc3de81de697d69cf6d254e3d85c5"
TEXT = rr.TEX.read_text(encoding="utf-8")
VALUES = dict(re.findall(r"^\\newcommand\{\\Round(\w+)\}\{([^{}%]*)\}$", TEXT, re.M))
POOLED, RUNS = SELECTOR["pooled"], SELECTOR["runs"]
ROTATIONS = [run for name, run in RUNS.items() if name.startswith("ID")]


def paper(name="main.tex"):
    return " ".join((ROOT / "paper" / name).read_text(encoding="utf-8").split())


def manuscript():
    """Main paper and supplement: the earlier rounds' text moved to the supplement in round 4."""
    return paper() + " " + paper("supplement.tex")


def test_tracked_outputs_were_rendered_from_the_reports():
    assert TEXT == rr.render_tex(FLOOR, SELECTOR, REFIT, LINUX, SENSITIVITY)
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
        for key, report in zip(
            ("floor", "selector", "refit", "linux", "sensitivity"), REPORTS, strict=True
        ):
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
        assert manuscript().count(path.name) == 1


def test_supplement_tables_keep_the_numbers_used_in_the_paper():
    labels = re.findall(r"\\label\{(tab:\w+)\}", paper("supplement.tex"))
    expected = ["floor", "floorerror", "selector", "selectorruns", "ablation"]
    expected += ["linuxcounts", "linuxesa", "sensgroups", "sensruns"]
    # Tables S8 to S16 keep their numbers; round 4 tables follow them.
    assert labels[7:16] == [f"tab:{name}" for name in expected]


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
    assert f"has {VALUES['RawAtoms']} of {raw['counts']['rows']:,} message rows" in manuscript()
    for phrase in (
        "come from \\RoundRawAtomEvents{} events, so they are not independent",
        "conditional on that model",
        "It assigns no confidence levels",
        "chosen after the archive had been inspected",
        "it is not a replication",
        "no released field can exclude it",
    ):
        assert phrase in manuscript()


def earlier_summary():
    """The supplement's summary of the earlier rounds, which holds their former abstract."""
    text = paper("supplement.tex").split(r"\paragraph{Summary of the earlier rounds.}", 1)[1]
    return text.split(r"\paragraph{End of summary.}", 1)[0]


def test_summary_states_dependence_exceptions_and_reconstruction_error():
    for macro in ("RawAtomEvents", "Exceptions", "ExceptionEvents", "TopWithin"):
        assert rf"\Round{macro}{{}}" in earlier_summary()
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
    assert "rest on different assumptions, and neither is a bound" in manuscript()
    assert "nearly circular" in paper("supplement.tex")
    assert "not bounds" in paper("supplement.tex")


def test_event_level_checks_are_reported_beside_message_counts():
    closer = FLOOR["tables"]["zenodo_raw"]["closer"]
    assert len({entry["of"] for entry in closer.values()}) == 3
    for macro in ("CloserFinal", "CloserRandom", "DetectFinal", "DetectRandom"):
        assert rf"\Round{macro}" in manuscript()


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
    assert "no demonstrated gain" in manuscript() and "no demonstrated advantage" in manuscript()
    assert "no demonstrated gain over using no gate" in earlier_summary()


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
    assert "cannot show that events are unrelated" in manuscript()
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
    assert "It does not show that gating helps" in manuscript()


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
    assert "The recall gap comes entirely from rotation 4" in manuscript()
    assert r"$(20\,\mathrm{FN}+\mathrm{FP})/n$" in paper("supplement.tex")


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
        assert rf"\Round{macro}" in manuscript()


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


def test_windows_refit_claim_is_limited_to_one_platform():
    assert WINDOWS_REPORT["platform"].startswith("Windows") and REFIT["errors"] == []
    assert REFIT["levels"] == {"byte-identical": REFIT["expected_archives"]}
    assert REFIT["compared_archives"] == REFIT["expected_archives"]
    assert "It is not independent replication" in paper()
    assert "TODO" not in paper() + paper("supplement.tex")


@pytest.mark.parametrize(
    ("value", "text"), [(0.0, "0.000"), (-0.0001, "0.000"), (0.02, "+0.020"), (-0.1, "-0.100")]
)
def test_signed_never_prints_a_signed_zero(value, text):
    assert rr.signed(value) == text


# Linux refit. Everything below reads the downloaded report. Nothing is refitted here.


def test_linux_report_is_the_unmodified_download():
    path = ROOT / "experiments/refit_linux.json"
    assert path.is_file()
    normalized = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(normalized).hexdigest() == LINUX_SHA256


def test_linux_run_recorded_commands_seeds_and_environment():
    windows, linux = WINDOWS_REPORT, LINUX_REPORT
    assert linux["platform"].startswith("Linux") and linux["machine"] == "x86_64"
    assert linux["command"][1:] == [
        "scripts/refit_compare.py",
        "--zenodo-zip",
        "/input/zenodo_4463683.zip",
        "--report",
        "/output/refit_linux.json",
    ]
    assert linux["require_identical"] is False and windows["require_identical"] is True
    for key in ("seeds", "paired_bootstrap_draws", "high_threshold", "input_sha256"):
        assert linux[key] == windows[key]
    assert linux["seeds"] == [42, 43, 44, 45, 46] and linux["paired_bootstrap_draws"] == 1000
    assert linux["python"].startswith("3.14.0") and windows["python"].startswith("3.14.0")
    # The fit source is the same text. Only the Windows checkout's line endings differ.
    assert linux["fit_source_hashes"] == linux["fit_source_hashes_lf"]
    assert windows["fit_source_hashes_lf"] == linux["fit_source_hashes_lf"]
    assert windows["fit_source_hashes"] != linux["fit_source_hashes"]
    before, after = windows["packages"], linux["packages"]
    differing = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    assert differing == {"nvidia-nccl-cu13", "pip"}
    assert after["numpy"] == before["numpy"] == REFIT["numpy"]
    assert "Intel" in windows["cpu"] and windows["logical_cpus"] == 28
    assert "AMD EPYC 9V74" in linux["cpu"] and linux["logical_cpus"] == 4
    for phrase in ("Intel i7-14700K with 28 logical CPUs", "AMD EPYC 9V74 with 4"):
        assert phrase in paper("supplement.tex")


def test_linux_comparison_completed_but_no_fit_agrees():
    report = LINUX_REPORT
    assert "failure" not in report and report["errors"] == []
    assert report["expected_archives"] == report["compared_archives"] == 66
    assert report["levels"] == {"different": 66} == LINUX["counts"]["all"]["levels"]
    assert {a["level"] for a in report["archives"].values()} == {"different"}
    for phrase in (
        "which is distinct from the fits agreeing",
        "The job succeeded because the comparison ran to the end",
        "reproduced none of the",
        "does not identify a cause",
        "supports no causal attribution",
        "neither supports nor contradicts",
        "The selector fit, the floor audit, and the exhibit model were not run on Linux",
    ):
        assert phrase in paper() + " " + paper("supplement.tex")


def test_linux_counts_recomputed_independently_of_the_renderer():
    archives = LINUX_REPORT["archives"]
    esa = {n: a for n, a in archives.items() if n.startswith("esa_")}
    sim = {n: a for n, a in archives.items() if n.startswith("sim_")}
    assert len(esa) + len(sim) == len(archives) == 66
    assert sorted(esa) == [
        f"esa_seed{seed}_{split}_predictions.npz"
        for seed, split in [(42, "official"), (42, "test")] + [(s, "test") for s in range(43, 47)]
    ]
    assert len(sim) == 60

    def tally(group):
        different = sum(len(a["array_differences"]) for a in group.values())
        changed = sum(1 for a in group.values() if a["selected_policy_changes"])
        calls = [v for a in group.values() for v in a["high_calls_match_by_model"].values()]
        everywhere = sum(
            1 for a in group.values() if False not in a["high_calls_match_by_model"].values()
        )
        return (
            len(group),
            sum(a["array_count"] for a in group.values()),
            different,
            changed,
            sum(calls),
            len(calls),
            everywhere,
        )

    # Pinned counts, so a changed report or a changed counting rule fails here.
    assert tally(archives) == (66, 4424, 2698, 42, 212, 416, 18)
    assert tally(esa) == (6, 384, 248, 4, 24, 36, 1)
    assert tally(sim) == (60, 4040, 2450, 38, 188, 380, 17)
    for name, key in (("all", "all"), ("esa", "esa"), ("sim", "sim")):
        group = {"all": archives, "esa": esa, "sim": sim}[name]
        counts = LINUX["counts"][key]
        assert (
            counts["archives"],
            counts["arrays"],
            counts["different_arrays"],
            counts["policy_changed"],
            counts["high_agree"],
            counts["high_checks"],
            counts["high_all"],
        ) == tally(group)
    for record in archives.values():
        assert record["selected_policy_matches"] is (not record["selected_policy_changes"])
        assert record["errors"] == []
    assert sum(len(a["selected_policy_changes"]) for a in archives.values()) == 56
    for macro, value in {
        "LinuxArchives": "66",
        "LinuxArrays": "4,424",
        "LinuxArraysDiffer": "2,698",
        "LinuxPolicy": "42",
        "LinuxHighAgree": "212",
        "LinuxHighChecks": "416",
        "LinuxHighAll": "18",
        "LinuxEsaArchives": "6",
        "LinuxEsaPolicy": "4",
        "LinuxSimArchives": "60",
        "LinuxSimPolicy": "38",
    }.items():
        assert VALUES[macro] == value


def test_linux_report_totals_are_checked():
    broken = json.loads(json.dumps(LINUX_REPORT))
    broken["compared_arrays"] += 1
    with pytest.raises(ValueError, match="totals"):
        rr.linux_inputs(broken)
    unknown = json.loads(json.dumps(LINUX_REPORT))
    unknown["archives"]["other_seed42_test_predictions.npz"] = unknown["archives"].pop(rr.OFFICIAL)
    with pytest.raises(ValueError, match="neither dataset"):
        rr.linux_inputs(unknown)


def test_linux_differences_are_in_fitted_outputs_only():
    for name, record in LINUX_REPORT["archives"].items():
        differences = record["array_differences"]
        assert not {"event_id", "y", "persistence"} & differences.keys(), name
        for entry in differences.values():
            assert entry["reference_dtype"] == entry["refit_dtype"]
            assert entry["reference_shape"] == entry["refit_shape"]
            assert entry["max_abs_difference"] is not None and entry["max_abs_difference"] > 0
        assert record["high_calls_match_by_model"]["persistence"] is True
    for macro in ("LinuxHighAll",):
        assert f"\\Round{macro}" in paper("supplement.tex")


TIES = {
    "esa_seed42_test_predictions.npz",
    "esa_seed43_test_predictions.npz",
    "esa_seed44_test_predictions.npz",
    "esa_seed46_test_predictions.npz",
}


def shipped(seed, split):
    path = ROOT / f"ml/artifacts/fmts_review/esa_seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))["evaluations"][split]


def test_linux_esa_claims_follow_from_the_report_and_the_shipped_reports():
    archives = LINUX_REPORT["archives"]
    official = archives[rr.OFFICIAL]["metric_changes"]
    ref = shipped(42, "official")
    hurdle, persistence = ref["models"]["decision_hurdle"], ref["models"]["persistence"]
    # The report's shipped values are the shipped files' values.
    assert official["/models/decision_hurdle/esa_loss"]["reference"] == hurdle["esa_loss"]
    assert official["/models/decision_hurdle/nonfloor_mae"]["reference"] == hurdle["nonfloor_mae"]
    assert official["/models/decision_hurdle/fp"]["reference"] == hurdle["fp"] == 63
    assert official["/models/direct/tp"]["reference"] == ref["models"]["direct"]["tp"] == 1
    tail = ref["intervals"]["direct"]["coverage"]["high"]["mondrian"]["coverage"]
    assert official["/intervals/direct/coverage/high/mondrian/coverage"]["reference"] == tail
    # The shipped tie with persistence, then Linux: one more false call and the same true calls.
    assert hurdle["esa_loss"] == persistence["esa_loss"] and hurdle["tp"] == persistence["tp"]
    assert "/models/decision_hurdle/tp" not in official
    assert official["/models/decision_hurdle/fp"]["refit"] == 64
    linux_loss = official["/models/decision_hurdle/esa_loss"]["refit"]
    assert linux_loss > persistence["esa_loss"]
    # Direct loses its one true high call, so its challenge loss is no longer defined.
    assert official["/models/direct/tp"]["refit"] == 0
    assert official["/models/direct/esa_loss"]["refit"] is None
    assert (VALUES["LinuxShippedFalse"], VALUES["LinuxFalse"]) == ("63", "64")
    assert (VALUES["LinuxShippedLoss"], VALUES["LinuxLoss"]) == ("0.694", "0.695")
    assert VALUES["LinuxShippedTail"] == "93.3" and VALUES["LinuxTail"] == "97.3"
    assert VALUES["LinuxShippedNonfloor"] == "3.192" and VALUES["LinuxNonfloor"] == "3.218"
    assert "still below persistence's \\OfficialPersistNonfloor" in manuscript()
    assert (
        official["/models/decision_hurdle/nonfloor_mae"]["reference"] < persistence["nonfloor_mae"]
    )
    assert official["/models/decision_hurdle/nonfloor_mae"]["refit"] < persistence["nonfloor_mae"]
    assert f"{persistence['nonfloor_mae']:.3f}" == "4.287"
    marginal = ref["intervals"]["direct"]["coverage"]["high"]["marginal"]["coverage"]
    assert official["/intervals/direct/coverage/high/marginal/coverage"]["reference"] == marginal
    assert (VALUES["LinuxShippedMarginal"], VALUES["LinuxMarginal"]) == ("24.0", "21.3")

    # No Linux ESA archive has the guarded hurdle below persistence in challenge loss.
    for name, record in archives.items():
        if not name.startswith("esa_"):
            continue
        seed, split = name.removeprefix("esa_seed").removesuffix("_predictions.npz").split("_")
        models = shipped(seed, split)["models"]
        changes = record["metric_changes"]
        assert not any(key.startswith("/models/persistence") for key in changes), name
        loss = changes.get("/models/decision_hurdle/esa_loss", {}).get(
            "refit", models["decision_hurdle"]["esa_loss"]
        )
        assert loss >= models["persistence"]["esa_loss"], name
        tie = loss == models["persistence"]["esa_loss"]
        # Ties: seeds 42, 43 and 46 as shipped, and 44 newly. Worse: 45 as shipped, and official.
        assert tie is (name in TIES), name

    # Redraw 44: the selected policy changed and the guarded hurdle's non-floor MAE moved.
    redraw = archives["esa_seed44_test_predictions.npz"]
    assert redraw["selected_policy_matches"] is False
    low, high = rr.change(redraw, "/models/decision_hurdle/nonfloor_mae")
    assert (f"{low:.3f}", f"{high:.3f}") == (
        VALUES["LinuxRedrawShipped"],
        VALUES["LinuxRedrawNonfloor"],
    )
    assert (VALUES["LinuxRedrawShipped"], VALUES["LinuxRedrawNonfloor"]) == ("3.661", "10.665")
    assert [row["policy_same"] for row in LINUX["esa"]] == [True, True, False, False, False, False]


def test_linux_ci_runs_are_cited_and_kept_apart():
    text = paper() + " " + paper("supplement.tex")
    for run in ("51012691381", "51012690577", "c0438af"):
        assert run in text
    refit, replay = text.index("51012691381"), text.index("51012690577")
    assert refit < replay


def test_no_active_document_calls_the_linux_refit_pending():
    stale = re.compile(
        r"(todo, not run|linux (refit )?has not run|linux has not|linux not run|"
        r"not yet (committed or )?hosted|linux refit, author|have never run|has never run)",
        re.I,
    )
    paths = [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]
    paths += [ROOT / "paper" / name for name in ("main.tex", "supplement.tex")]
    for path in paths:
        flat = " ".join(path.read_text(encoding="utf-8").split())
        assert not stale.search(flat), (path.name, stale.search(flat).group(0))


# XGBoost seed and thread sensitivity. Counts are recomputed here without the renderer's helpers.


def test_sensitivity_counts_recomputed_independently():
    runs = SENS_REPORT["runs"]
    assert len(runs) == 22 and sum(run["is_baseline"] for run in runs) == 1
    seeds = [run for run in runs if run["group"].startswith("seeds_")]
    assert all(run["n_jobs"] == 4 for run in seeds)
    assert sorted(run["xgboost_seed"] for run in seeds) == [*range(42, 52), *range(1042, 1052)]
    threads = [run for run in runs if run["group"] == "threads_seed42"]
    assert [(run["xgboost_seed"], run["n_jobs"]) for run in threads] == [(42, 1), (42, 2)]

    def outcome(run, split):
        models = run["splits"][split]
        loss, base = models["decision_hurdle"]["esa_loss"], models["persistence"]["esa_loss"]
        return "tie" if loss == base else "better" if loss < base else "worse"

    official = [outcome(run, "official") for run in seeds]
    assert [official.count(k) for k in ("tie", "worse", "better")] == [7, 11, 2]
    assert {outcome(run, "test") for run in seeds} == {"tie"}
    assert sorted(run["xgboost_seed"] for run, o in zip(seeds, official) if o == "better") == [
        47,
        1044,
    ]
    for split in ("test", "official"):
        change = [run["splits"][split]["decision_hurdle_minus_persistence"] for run in seeds]
        assert all(c["mae"] < 0 for c in change)
        worse = [run["xgboost_seed"] for run, c in zip(seeds, change) if c["nonfloor_mae"] >= 0]
        assert worse == [1044]
    # Persistence is one fixed forecast in every run, and the recorded fit is the shipped one.
    assert len({run["splits"]["official"]["persistence"]["esa_loss"] for run in runs}) == 1
    assert SENS_REPORT["baseline_verification"]["all_equal"] is True
    base = next(run for run in runs if run["is_baseline"])
    assert (
        (base["xgboost_seed"], base["n_jobs"])
        == (42, 4)
        == (42, SENS_REPORT["design"]["baseline"]["n_jobs"])
    )
    assert outcome(base, "official") == "tie"
    by_threads = {run["n_jobs"]: outcome(run, "official") for run in threads}
    assert by_threads == {1: "tie", 2: "worse"}
    assert SENS_REPORT["design"]["reviewer_probed_seeds"] == [1042, 1043, 1044]
    assert [r["xgboost_seed"] for r in runs if r["reviewer_probed"]] == [1042, 1043, 1044]
    probed = {
        run["xgboost_seed"]: outcome(run, "official") for run in seeds if run["reviewer_probed"]
    }
    assert probed == {1042: "worse", 1043: "worse", 1044: "better"}
    policies = [
        run["selected_policy"] for run in seeds if run["selected_policy"] != base["selected_policy"]
    ]
    assert len(policies) == 4
    losses = [run["splits"]["official"]["decision_hurdle"]["esa_loss"] for run in seeds]
    assert len(seeds) == 20 and min(losses) < base["splits"]["official"]["persistence"]["esa_loss"]
    for macro, value in {
        "SensFits": "20",
        "SensTie": "7",
        "SensWorse": "11",
        "SensBetter": "2",
        "SensTestTie": "20",
        "SensMaeLower": "20",
        "SensPolicy": "4",
        "SensWorstSeed": "1044",
        "SensLossLow": "0.686",
        "SensLossHigh": "0.696",
        "SensWorstNonfloor": "+4.266",
    }.items():
        assert VALUES[macro] == value, macro


def test_sensitivity_report_is_consistent_and_checked():
    pooled = SENSITIVITY["pooled"]
    assert (pooled["official"], pooled["test"]) == (
        {"tie": 7, "worse": 11, "better": 2},
        {"tie": 20},
    )
    for name in rr.SEED_GROUPS:
        reported = SENS_REPORT["summary"][name]["official"]
        counts = SENSITIVITY["groups"][name]["official"]
        assert (counts["tie"], counts["worse"], counts["better"]) == (
            reported["runs_equal_to_persistence_loss"],
            reported["runs_above_persistence_loss"],
            reported["runs_below_persistence_loss"],
        )
    broken = json.loads(json.dumps(SENS_REPORT))
    broken["summary"]["seeds_42_51"]["official"]["runs_below_persistence_loss"] += 1
    with pytest.raises(ValueError, match="summary"):
        rr.sensitivity_inputs(broken)
    extra = json.loads(json.dumps(SENS_REPORT))
    extra["runs"][0]["group"] = "other"
    with pytest.raises(ValueError, match="group"):
        rr.sensitivity_inputs(extra)
    # The Linux refit's loss lies within the Windows range. That is all this says about Linux.
    linux_loss = LINUX_REPORT["archives"][rr.OFFICIAL]["metric_changes"][
        "/models/decision_hurdle/esa_loss"
    ]["refit"]
    low, high = pooled["loss_range"]
    assert low < linux_loss < high


def test_sensitivity_wording_is_descriptive():
    text = paper() + " " + paper("supplement.tex")
    for phrase in (
        "names no cause",
        "not independent",
        "exploratory",
        "varies only the random seed and thread count",
        "In these five fits challenge loss never improves",
        "reviewer-probed",
        "says nothing about what differed on Linux",
    ):
        assert phrase in text, phrase
    assert "TODO" not in text
    # The five shipped redraws are still the ones the main text says never improve.
    for seed, split in [(42, "test"), (43, "test"), (44, "test"), (45, "test"), (46, "test")]:
        models = shipped(seed, split)["models"]
        assert models["decision_hurdle"]["esa_loss"] >= models["persistence"]["esa_loss"]
