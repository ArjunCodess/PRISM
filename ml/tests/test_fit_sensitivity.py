"""Check the exploratory XGBoost RNG and thread-count sensitivity analysis."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import fit_sensitivity as fs

CFG = json.loads((ROOT / "experiments/fmts_review.json").read_text(encoding="utf-8"))
TRACKED = ROOT / "experiments/fit_sensitivity.json"


def test_variants_cover_requested_seeds_and_threads_once():
    runs = fs.variants()
    keys = [(run["xgboost_seed"], run["n_jobs"]) for run in runs]
    assert len(keys) == len(set(keys)) == 22
    assert {seed for seed, jobs in keys if jobs == 4} == set(range(42, 52)) | set(range(1042, 1052))
    assert {jobs for seed, jobs in keys if seed == 42} == {1, 2, 4}
    assert set(fs.REVIEWER_PROBED_SEEDS) <= set(fs.SEED_GROUPS["seeds_1042_1051"])


def test_override_forces_rng_and_threads_then_restores():
    class Regressor:
        def __init__(self, **params):
            self.params = params

    class Classifier(Regressor):
        pass

    module = SimpleNamespace(XGBRegressor=Regressor, XGBClassifier=Classifier)
    with pytest.raises(RuntimeError):
        with fs.xgboost_override(module, 1043, 2) as built:
            model = module.XGBRegressor(random_state=42, n_jobs=4, max_depth=3)
            classifier = module.XGBClassifier(random_state=42, n_jobs=4)
            raise RuntimeError
    assert model.params == {"random_state": 1043, "n_jobs": 2, "max_depth": 3}
    assert isinstance(classifier, Classifier) and classifier.params["random_state"] == 1043
    assert built == {"Regressor": 1, "Classifier": 1}
    assert module.XGBRegressor is Regressor and module.XGBClassifier is Classifier


@pytest.fixture
def baseline(tmp_path):
    parts = {
        split: pd.DataFrame({"event_id": [1, 2, 3], "y": [-30.0, -7.0, -5.0]})
        for split in ("test", "official")
    }
    predictions = {
        split: {name: np.array([-29.0, -6.5, -5.5]) for name in fs.VERIFIED_ARRAYS[2:]}
        for split in parts
    }
    raw = {split: np.array([0.9, 0.2, 0.1]) for split in parts}
    probability = {split: np.array([0.8, 0.3, 0.1]) for split in parts}
    for split in parts:
        np.savez_compressed(
            tmp_path / f"esa_seed42_{split}_predictions.npz",
            event_id=parts[split].event_id.to_numpy(),
            y=parts[split].y.to_numpy(),
            raw_floor_probability=raw[split],
            calibrated_floor_probability=probability[split],
            **predictions[split],
        )
    return parts, predictions, raw, probability, tmp_path


def run_verify(monkeypatch, parts, predictions, raw, probability, reference):
    monkeypatch.setattr(fs, "ROOT", reference)
    return fs.verify_baseline(parts, predictions, raw, probability, reference)


def test_baseline_verification_accepts_identical_arrays(monkeypatch, baseline):
    result = run_verify(monkeypatch, *baseline)
    assert result["all_equal"]
    assert result["official"]["archive"] == "esa_seed42_official_predictions.npz"


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["official"].__setitem__("decision_hurdle", np.array([-29.0, -6.5, -5.4])),
        lambda p: p["test"].__setitem__("direct", np.array([-29.0, -6.5, -5.5], np.float32)),
    ],
)
def test_baseline_verification_rejects_value_or_dtype_change(monkeypatch, baseline, change):
    parts, predictions, raw, probability, reference = baseline
    change(predictions)
    result = run_verify(monkeypatch, parts, predictions, raw, probability, reference)
    assert not result["all_equal"]


def test_run_summary_reports_selected_policy_losses_and_calls():
    y = np.array([-30.0, -30.0, -10.0, -5.0, -3.0])
    parts = {split: pd.DataFrame({"y": y}) for split in fs.SPLITS}
    persistence = np.array([-20.0, -7.0, -9.0, -6.5, -8.0])
    hurdle = np.array([-30.0, -7.0, -9.0, -5.5, -4.0])
    predictions = {
        split: {"persistence": persistence, "decision_hurdle": hurdle} for split in fs.SPLITS
    }
    selection = {"decision_parameters": (0.95, 1.0, True), "old_mae_threshold": 0.15}
    run = fs.summarize_run(parts, predictions, selection, CFG)
    assert run["selected_policy"] == {
        "hurdle_threshold": 0.95,
        "blend_weight": 1.0,
        "high_risk_guard": True,
    }
    official = run["splits"]["official"]
    assert official["persistence"]["high_calls"] == 0
    assert official["persistence"]["esa_loss"] is None  # F2 is zero without a true positive.
    assert official["decision_hurdle"]["high_calls"] == 2
    delta = official["decision_hurdle_minus_persistence"]
    assert delta["esa_loss"] is None
    assert delta["mae"] == pytest.approx(-(10 + 1 + 4) / 5)
    assert delta["high_calls"] == 2
    assert fs.high_call_flips(hurdle, persistence, -6.0) == 2


def test_group_summary_counts_policies_and_persistence_comparison():
    def run(policy, loss):
        rows = {"persistence": {"esa_loss": 0.5}, "decision_hurdle": {"esa_loss": loss}}
        return {"selected_policy": policy, "splits": {"test": rows, "official": rows}}

    a, b = {"hurdle_threshold": 0.95}, {"hurdle_threshold": 0.3}
    summary = fs.summarize_group([run(a, 0.5), run(a, 0.6), run(b, 0.4), run(b, None)])
    assert sorted(item["runs"] for item in summary["selected_policies"]) == [2, 2]
    official = summary["official"]
    assert official["runs_equal_to_persistence_loss"] == 1
    assert official["runs_above_persistence_loss"] == 2
    assert official["runs_below_persistence_loss"] == 1
    assert official["runs_with_infinite_esa_loss"] == 1
    assert (official["decision_hurdle_esa_loss_min"], official["decision_hurdle_esa_loss_max"]) == (
        0.4,
        0.6,
    )


@pytest.mark.parametrize(
    ("report", "threads"),
    [
        ("ml/artifacts/sensitivity.json", "1"),
        ("submissions/sensitivity.json", "1"),
        ("sensitivity.json", None),
    ],
)
def test_main_rejects_protected_report_or_unpinned_openblas(monkeypatch, tmp_path, report, threads):
    if threads is None:
        monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
        report = str(tmp_path / report)
    else:
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", threads)
        report = str(ROOT / report)
    monkeypatch.setattr(fs, "load_esa_parts", lambda cfg: pytest.fail("fit should not start"))
    with pytest.raises(SystemExit):
        fs.main(["--report", report])


@pytest.mark.skipif(not TRACKED.is_file(), reason="sensitivity report not generated")
def test_tracked_report_matches_design_and_frozen_reference():
    report = json.loads(TRACKED.read_text(encoding="utf-8"))
    assert report["baseline_verification"]["all_equal"]
    assert report["environment"]["OPENBLAS_NUM_THREADS"] == "1"
    assert report["design"]["seed_groups"] == fs.SEED_GROUPS
    assert report["design"]["reviewer_probed_seeds"] == fs.REVIEWER_PROBED_SEEDS
    runs = report["runs"]
    assert [(r["xgboost_seed"], r["n_jobs"]) for r in runs] == [
        (v["xgboost_seed"], v["n_jobs"]) for v in fs.variants()
    ]
    assert all(
        r["xgboost_models_overridden"] == {"XGBRegressor": 3, "XGBClassifier": 1} for r in runs
    )
    (base,) = [r for r in runs if r["is_baseline"]]
    frozen = json.loads(
        (ROOT / "ml/artifacts/fmts_review/esa_seed42.json").read_text(encoding="utf-8")
    )
    policy = base["selected_policy"]
    assert [policy["hurdle_threshold"], policy["blend_weight"], policy["high_risk_guard"]] == (
        frozen["selection"]["decision_parameters"]
    )
    for split in ("test", "official"):
        for model in fs.REPORTED_MODELS:
            assert base["splits"][split][model]["esa_loss"] == pytest.approx(
                frozen["evaluations"][split]["models"][model]["esa_loss"], rel=0, abs=0
            )
            assert base["splits"][split][model]["mae"] == pytest.approx(
                frozen["evaluations"][split]["models"][model]["mae"], rel=0, abs=0
            )
    assert base["official_decision_hurdle_high_call_flips_vs_baseline"] == 0
