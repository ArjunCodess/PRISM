from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import platform_tolerance as pt

REFERENCE = ROOT / "ml/artifacts/fmts_review"
PROBE_REPORT = ROOT / "experiments/platform_probe.json"


# ---------------------------------------------------------------- arrays


def test_identical_float_array():
    a = np.array([0.1, 0.2, np.nan])
    result = pt.compare_array(a, a.copy())
    assert result["status"] == "identical" and result["elements_unequal"] == 0
    assert result["max_abs"] == 0.0


def test_float_noise_is_within_tolerance_but_not_identical():
    a = np.array([0.1, 0.2, 0.3])
    b = a + np.array([0.0, 1e-9, -2e-9])
    result = pt.compare_array(a, b)
    assert result["status"] == "within_tolerance"
    assert result["elements_unequal"] == 2
    assert result["elements_outside_tolerance"] == 0
    assert result["max_abs"] == pytest.approx(2e-9)


def test_large_float_difference_is_outside_tolerance():
    a = np.zeros(4)
    b = np.array([0.0, 0.0, 0.18, 1e-7])
    result = pt.compare_array(a, b)
    assert result["status"] == "outside_tolerance"
    assert result["elements_outside_tolerance"] == 1
    assert result["elements_above_float_noise"] == 1
    assert result["max_abs"] == pytest.approx(0.18)
    assert result["median_abs_unequal"] == pytest.approx((0.18 + 1e-7) / 2)


def test_relative_tolerance_scales_with_magnitude():
    a = np.array([-30.0, -12.0])
    b = a * (1 + 5e-7)
    assert pt.compare_array(a, b, atol=0.0, rtol=1e-6)["status"] == "within_tolerance"
    assert pt.compare_array(a, b, atol=0.0, rtol=1e-8)["status"] == "outside_tolerance"


def test_nan_against_number_is_outside_tolerance():
    result = pt.compare_array(np.array([np.nan, 1.0]), np.array([0.0, 1.0]))
    assert result["status"] == "outside_tolerance" and result["max_abs"] is None


def test_discrete_arrays_must_match_exactly():
    a = np.array([True, False, True])
    assert pt.compare_array(a, a.copy())["status"] == "identical"
    flipped = pt.compare_array(a, np.array([True, True, True]))
    assert flipped["status"] == "mismatch" and flipped["elements_unequal"] == 1


def test_exact_float_array_ignores_tolerance():
    a = np.array([-30.0, -10.0])
    result = pt.compare_array(a, a + 1e-12, exact=True)
    assert result["kind"] == "discrete" and result["status"] == "mismatch"


@pytest.mark.parametrize("candidate", [np.zeros(3), np.zeros((2, 2)), np.zeros(2, dtype=bool)])
def test_shape_or_kind_change_is_incompatible(candidate):
    assert pt.compare_array(np.zeros(2), candidate)["status"] == "incompatible"


def test_classify_max_difference():
    assert pt.classify_max_difference(0.0, exact=True) == "identical"
    assert pt.classify_max_difference(5e-7) == "float_noise"
    assert pt.classify_max_difference(1e-4) == "small"
    assert pt.classify_max_difference(0.18) == "large"
    assert pt.classify_max_difference(None) == "large"
    assert pt.classify_max_difference(math.inf) == "large"


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("direct", "point_prediction"),
        ("decision_hurdle_set_review", "set_review"),
        ("old_hurdle_marginal_covered", "marginal_covered"),
        ("raw_floor_probability", "raw_floor_probability"),
        ("y", "y"),
    ],
)
def test_array_family(name, family):
    assert pt.array_family(name) == family


# ---------------------------------------------------------------- selections


def row(parameters, esa, cost, mae):
    return {
        "parameters": list(parameters),
        "validation": {"esa_loss": esa, "decision_cost": cost, "nonfloor_mae": mae},
    }


CANDIDATES = [
    row((0.9, 1.0, True), 0.70, 0.050, 3.0),
    row((0.95, 1.0, True), 0.70, 0.050, 2.9),  # selected on non-floor MAE
    row((0.5, 1.0, False), 0.71, 0.040, 2.0),
    row((0.05, 0.0, False), None, 0.010, 1.0),  # infinite ESA loss
]


def test_selection_key_matches_frozen_rule():
    assert pt.selection_key(CANDIDATES[3]["validation"]) == (math.inf, 0.01, 1.0)
    assert pt.selection_key({"esa_loss": 0.5, "decision_cost": 0.1, "nonfloor_mae": None}) == (
        0.5,
        0.1,
        0.0,
    )


def test_key_margin_uses_first_differing_component():
    margin = pt.key_margin((0.7, 0.05, 2.9), (0.7, 0.05, 3.0))
    assert margin["component"] == 2
    assert margin["relative"] == pytest.approx(0.1 / 3.0)
    assert pt.key_margin((0.7, 0.05, 2.9), (0.7, 0.05, 2.9))["relative"] == 0.0
    assert pt.key_margin((0.7, 0.0, 0.0), (math.inf, 0.0, 0.0))["relative"] == math.inf


def test_policy_margins_rank_the_other_choice():
    margins = pt.policy_margins(CANDIDATES, (0.5, 1.0, False))
    assert margins["selected"] == [0.95, 1.0, True]
    assert margins["runner_up"]["policy"] == [0.9, 1.0, True]
    assert margins["runner_up"]["component"] == 2
    assert margins["between_choices"]["rank"] == 2
    assert margins["between_choices"]["component"] == 0
    assert margins["between_choices"]["relative"] == pytest.approx(0.01 / 0.71)
    assert margins["exact_ties_with_selected"] == 0
    assert pt.policy_margins(CANDIDATES, (9, 9, 9))["between_choices"] is None


def test_exact_ties_are_counted_and_skipped_for_runner_up():
    tied = [*CANDIDATES, row((0.3, 1.0, True), 0.70, 0.050, 2.9)]
    margins = pt.policy_margins(tied)
    assert margins["exact_ties_with_selected"] == 1
    assert margins["runner_up"]["policy"] == [0.9, 1.0, True]


def test_compare_selection_statuses():
    small = {"relative": 0.001}
    large = {"relative": 0.2}
    assert pt.compare_selection([1, 2], [1, 2], [large], 0.01) == "match"
    assert pt.compare_selection([1, 2], [1, 3], [small, small], 0.01) == "near_tie"
    assert pt.compare_selection([1, 2], [1, 3], [small, large], 0.01) == "flip"
    assert pt.compare_selection([1, 2], [1, 3], [None, None], 0.01) == "flip"


def test_threshold_margin():
    margin = pt.threshold_margin({"0.10": 5.0, "0.15": 4.9, "0.20": 4.95})
    assert margin["selected"] == pytest.approx(0.15) and margin["runner_up"] == pytest.approx(0.2)
    assert margin["relative"] == pytest.approx(0.05 / 4.9)


def test_selection_summary_counts_near_ties():
    selections = [
        {
            "changed": ["decision_parameters"],
            "reference_margin_to_refit_choice": {"relative": 0.001},
            "reference_runner_up_margin": {"relative": 0.001},
        },
        {
            "changed": ["decision_parameters", "old_mae_threshold"],
            "reference_margin_to_refit_choice": {"relative": 0.3},
            "reference_runner_up_margin": {"relative": 0.001},
        },
        {
            "changed": [],
            "reference_margin_to_refit_choice": None,
            "reference_runner_up_margin": {"relative": 0.05},
        },
    ]
    summary = pt.summarize_selection_margins(selections, 0.01)
    assert summary["decision_policy_changed"] == 2
    assert summary["old_mae_threshold_changed"] == 1
    assert summary["runs_with_any_selection_change"] == 2
    assert summary["changed_policies_within_min_margin_in_reference"] == 1
    assert summary["unchanged_policies_within_min_margin"] == 0


# ---------------------------------------------------------------- directories


def write_run(directory: Path, label: str, arrays: dict, choice, threshold=0.15, rows=None):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{label}_test_predictions.npz", **arrays)
    report = {
        "selection": {
            "decision_parameters": list(choice),
            "old_mae_threshold": threshold,
            "candidates": rows if rows is not None else CANDIDATES,
        }
    }
    (directory / f"{label}.json").write_text(json.dumps(report), encoding="utf-8")


ARRAYS = {
    "event_id": np.arange(4),
    "y": np.array([-30.0, -10.0, -5.0, -30.0]),
    "direct": np.array([-20.0, -11.0, -6.0, -29.0]),
    "direct_set_review": np.array([False, True, True, False]),
}
CHOICE = (0.95, 1.0, True)


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    write_run(tmp_path / "reference", "esa_seed42", ARRAYS, CHOICE)
    return tmp_path / "reference"


def candidate(tmp_path: Path, arrays=None, choice=CHOICE, threshold=0.15, rows=None) -> Path:
    write_run(
        tmp_path / "candidate" / "esa", "esa_seed42", arrays or ARRAYS, choice, threshold, rows
    )
    return tmp_path / "candidate"


def test_identical_refit_passes(reference, tmp_path):
    result = pt.verify_directory(reference, candidate(tmp_path))
    assert result["passed"] and result["archives_within_tolerance"] == 1
    assert result["selections"]["esa_seed42"] == {
        "decision_parameters": "match",
        "old_mae_threshold": "match",
    }


def test_float_noise_refit_passes(reference, tmp_path):
    arrays = {**ARRAYS, "direct": ARRAYS["direct"] + 1e-9}
    result = pt.verify_directory(reference, candidate(tmp_path, arrays))
    assert result["passed"]
    assert result["archives"]["esa_seed42_test_predictions.npz"]["status_counts"] == {
        "identical": 3,
        "within_tolerance": 1,
    }


def test_large_prediction_difference_fails(reference, tmp_path):
    arrays = {**ARRAYS, "direct": ARRAYS["direct"] + np.array([0, 0, 0.5, 0])}
    result = pt.verify_directory(reference, candidate(tmp_path, arrays))
    assert not result["passed"]
    assert result["archives"]["esa_seed42_test_predictions.npz"]["failing_arrays"] == ["direct"]


def test_flipped_set_membership_fails(reference, tmp_path):
    arrays = {**ARRAYS, "direct_set_review": np.array([True, True, True, False])}
    assert not pt.verify_directory(reference, candidate(tmp_path, arrays))["passed"]


def test_changed_labels_fail_even_within_tolerance(reference, tmp_path):
    arrays = {**ARRAYS, "y": ARRAYS["y"] + 1e-12}
    result = pt.verify_directory(reference, candidate(tmp_path, arrays))
    assert result["archives"]["esa_seed42_test_predictions.npz"]["failing_arrays"] == ["y"]


def test_near_tie_policy_change_is_accepted(reference, tmp_path):
    # (0.9, 1.0, True) trails the shipped choice only on non-floor MAE by 0.1/3.0 = 3.3%.
    result = pt.verify_directory(
        reference, candidate(tmp_path, choice=(0.9, 1.0, True)), min_margin=0.05
    )
    assert result["passed"]
    assert result["selections"]["esa_seed42"]["decision_parameters"] == "near_tie"


def test_policy_change_beyond_margin_fails(reference, tmp_path):
    result = pt.verify_directory(
        reference, candidate(tmp_path, choice=(0.9, 1.0, True)), min_margin=0.01
    )
    assert not result["passed"]
    assert result["selections"]["esa_seed42"]["decision_parameters"] == "flip"


def test_policy_change_must_be_a_near_tie_in_the_refit_as_well(reference, tmp_path):
    rows = [
        row((0.9, 1.0, True), 0.50, 0.050, 3.0),
        row((0.95, 1.0, True), 0.70, 0.050, 2.9),
        *CANDIDATES[2:],
    ]
    result = pt.verify_directory(
        reference, candidate(tmp_path, choice=(0.9, 1.0, True), rows=rows), min_margin=0.05
    )
    assert result["selections"]["esa_seed42"]["decision_parameters"] == "flip"


def test_old_threshold_change_fails(reference, tmp_path):
    result = pt.verify_directory(reference, candidate(tmp_path, threshold=0.2))
    assert not result["passed"]
    assert result["selections"]["esa_seed42"]["old_mae_threshold"] == "flip"


def test_missing_and_unexpected_archives_fail(reference, tmp_path):
    other = candidate(tmp_path)
    (other / "esa/esa_seed42_test_predictions.npz").rename(other / "esa/x_test_predictions.npz")
    result = pt.verify_directory(reference, other)
    assert not result["passed"]
    assert "missing archive: esa_seed42_test_predictions.npz" in result["errors"]
    assert "unexpected archive: x_test_predictions.npz" in result["errors"]


def test_missing_array_fails(reference, tmp_path):
    arrays = {k: v for k, v in ARRAYS.items() if k != "direct"}
    result = pt.verify_directory(reference, candidate(tmp_path, arrays))
    entry = result["archives"]["esa_seed42_test_predictions.npz"]
    assert not result["passed"] and entry["missing_or_unexpected_arrays"] == ["direct"]


# ---------------------------------------------------------------- recorded evidence


def test_recorded_linux_refit_is_not_float_noise():
    import platform_probe

    report = json.loads((ROOT / "experiments/refit_linux.json").read_text(encoding="utf-8"))
    result = platform_probe.analyze_report(report)
    assert result["archives"] == 66 and result["arrays"] == 4424
    grades = result["array_grades"]
    assert grades.get("float/float_noise", 0) == 0
    assert grades["float/large"] == 1753 and grades["float/small"] == 80
    differing = sum(n for k, n in grades.items() if not k.endswith("/identical"))
    assert differing == 2698
    summary = result["selection_summary"]
    assert summary["runs"] == 65
    assert summary["runs_with_any_selection_change"] == 42
    assert summary["decision_policy_changed"] == 19
    assert summary["old_mae_threshold_changed"] == 37
    assert summary["changed_policies_within_min_margin_in_reference"] == 11


def test_probe_variant_wrapper_overrides_and_restores():
    import platform_probe

    class Model:
        def __init__(self, **params):
            self.params = params

        def fit(self, x, y):
            return self

        def predict(self, x):
            return x

    class Module:
        XGBRegressor = Model
        XGBClassifier = Model

    with platform_probe.xgboost_variant(Module, {"n_jobs": 1}, None) as built:
        model = Module.XGBRegressor(n_jobs=4, random_state=42)
        model.fit(np.zeros((2, 1)), np.zeros(2))
    assert model.params == {"n_jobs": 1, "random_state": 42}
    assert len(built) == 1
    assert Module.XGBRegressor is Model


@pytest.mark.skipif(not PROBE_REPORT.is_file(), reason="probe report not recorded")
def test_recorded_probe_baseline_reproduces_shipped_arrays():
    report = json.loads(PROBE_REPORT.read_text(encoding="utf-8"))
    windows = report["windows_probe"]["datasets"]
    for dataset in ("esa", "simulation"):
        assert windows[dataset]["baseline"]["identical_to_shipped"]
        assert windows[dataset]["baseline_repeat"]["identical_to_shipped"]


def _probe_report():
    return json.loads(PROBE_REPORT.read_text(encoding="utf-8"))


def _group_of(groups, variant):
    return next(set(g) for g in groups if variant in g)


@pytest.mark.skipif(not PROBE_REPORT.is_file(), reason="probe report not recorded")
@pytest.mark.parametrize("dataset", ["esa", "simulation"])
def test_recorded_windows_settings_that_do_not_change_output(dataset):
    groups = _probe_report()["windows_probe"]["identical_groups"][dataset]
    assert _group_of(groups, "baseline") == {
        "baseline",
        "baseline_repeat",
        "float32_inputs",
        "one_ulp_float32_inputs",
        "openblas_threads_1",
    }


@pytest.mark.skipif(not PROBE_REPORT.is_file(), reason="probe report not recorded")
@pytest.mark.parametrize("dataset", ["esa", "simulation"])
def test_recorded_windows_thread_dependence_comes_from_row_subsampling(dataset):
    groups = _probe_report()["windows_probe"]["identical_groups"][dataset]
    threads = ["baseline", "n_jobs_1", "n_jobs_2", "n_jobs_8"]
    assert len({frozenset(_group_of(groups, v)) for v in threads}) == 4
    assert _group_of(groups, "omp_threads_1") == {"n_jobs_1", "omp_threads_1"}
    assert {"no_row_subsample", "no_row_subsample_n_jobs_1"} <= _group_of(
        groups, "no_row_subsample"
    )
    assert {"no_subsample", "no_subsample_n_jobs_1"} <= _group_of(groups, "no_subsample")


@pytest.mark.skipif(not PROBE_REPORT.is_file(), reason="probe report not recorded")
def test_recorded_windows_column_sampling_alone_keeps_thread_dependence():
    groups = _probe_report()["windows_probe"]["identical_groups"]["simulation"]
    assert "no_column_subsample_n_jobs_1" not in _group_of(groups, "no_column_subsample")


@pytest.mark.skipif(not PROBE_REPORT.is_file(), reason="probe report not recorded")
def test_recorded_linux_fit_is_thread_invariant_and_differs_from_windows():
    report = _probe_report()
    groups = report["linux_probe"]["identical_groups"]["esa"]
    assert _group_of(groups, "baseline") == {
        "baseline",
        "baseline_repeat",
        "n_jobs_1",
        "n_jobs_2",
        "n_jobs_8",
    }
    assert not report["linux_probe"]["datasets"]["esa"]["baseline"]["identical_to_shipped"]
    for dataset, rows in report["windows_probe_vs_linux_refit"].items():
        assert rows, dataset
        assert not any(row["xgboost_outputs_identical"] for row in rows.values())


@pytest.mark.skipif(not PROBE_REPORT.is_file(), reason="probe report not recorded")
def test_recorded_wsl_refit_mostly_reproduces_ci_refit():
    agreement = _probe_report()["linux_wsl_refit"]["agreement_with_ci_refit"]
    assert agreement == {
        "differing_arrays_with_equal_max_abs_difference": 2445,
        "differing_arrays_with_unequal_max_abs_difference": 253,
        "archives_with_equal_policy_changes": 64,
        "archives_with_equal_metric_changes": 32,
        "archives": 66,
    }
