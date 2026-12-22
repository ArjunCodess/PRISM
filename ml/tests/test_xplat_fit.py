import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fmts_review  # noqa: E402
import xplat_fit as xf  # noqa: E402

CFG = json.loads((ROOT / "experiments/fmts_review.json").read_text(encoding="utf-8"))


def grid(n=20000, low=-40.0, high=40.0):
    return np.random.Generator(np.random.PCG64(7)).uniform(low, high, n)


def test_exp_matches_libm_to_rounding():
    x = np.r_[grid(), [-700.0, -1e-300, 0.0, 1e-300, 0.5, 1.0, 700.0, 709.0]]
    reference = np.exp(x)
    relative = np.abs(xf.det_exp(x) - reference) / reference
    assert np.max(relative) < 5e-16
    assert xf.det_exp(np.array([0.0]))[0] == 1.0
    # Subnormal results are only accurate in absolute terms (never reached by the fit).
    tiny = np.array([-745.0, -740.0, -720.0])
    assert np.max(np.abs(xf.det_exp(tiny) - np.exp(tiny))) < 1e-320


def test_log_matches_libm_to_rounding():
    x = np.r_[np.exp(grid()), [5e-324, 1e-300, 0.5, 1.0, 2.0, 1e300, np.finfo(float).max]]
    error = np.abs(xf.det_log(x) - np.log(x))
    assert np.max(error / np.maximum(1.0, np.abs(np.log(x)))) < 5e-16
    assert xf.det_log(np.array([1.0]))[0] == 0.0
    with pytest.raises(ValueError):
        xf.det_log(np.array([0.0]))


def test_sigmoid_and_logit():
    z = grid(low=-30, high=30)
    p = xf.det_sigmoid(z)
    assert np.max(np.abs(p - 1 / (1 + np.exp(-z)))) < 1e-15
    assert np.max(np.abs(xf.det_sigmoid(-z) - (1.0 - p))) < 1e-15
    inner = np.clip(p, 1e-6, 1 - 1e-6)
    assert np.max(np.abs(xf.det_logit(inner) - np.log(inner / (1 - inner)))) < 1e-13
    assert np.all(np.isfinite(xf.det_sigmoid(np.array([-1e4, 1e4]))))


def test_fsum_is_exactly_rounded():
    assert xf.fsum([1e16, 1.0, -1e16]) == 1.0
    assert xf.fsum(np.full(10, 0.1)) == 1.0


def test_canonical_features():
    frame = pd.DataFrame({"a": [1.0, -0.0, np.nan], "b": [0.1, 2.0, 3.0]})
    values = xf.canonical_features(frame)
    assert values.dtype == np.float32
    assert np.signbit(values[1, 0]) == np.False_
    assert np.isnan(values[2, 0])
    nan_bits = values.view(np.uint32)[2, 0]
    assert nan_bits == np.array([np.nan], dtype=np.float32).view(np.uint32)[0]
    assert values[0, 1] == np.float32(0.1)


def test_row_masks_are_reproducible_and_rate_correct():
    first, second = xf.row_masks(42, 0, 50000, 0.85), xf.row_masks(42, 0, 50000, 0.85)
    a, b = first(), second()
    assert np.array_equal(a, b)
    assert abs(a.mean() - 0.85) < 0.01
    assert not np.array_equal(first(), a)  # a fresh mask every round
    assert not np.array_equal(xf.row_masks(42, 1, 50000, 0.85)(), a)
    assert xf.row_masks(42, 0, 10, None) is None


def test_array_digest_covers_dtype_and_shape():
    a = np.arange(6, dtype=np.float64)
    assert xf.array_digest(a) == xf.array_digest(a.copy())
    assert xf.array_digest(a) != xf.array_digest(a.astype(np.float32))
    assert xf.array_digest(a) != xf.array_digest(a.reshape(2, 3))


def test_platt_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.Generator(np.random.PCG64(3))
    score = rng.normal(size=4000)
    target = (rng.random(4000) < 1 / (1 + np.exp(-(1.7 * score - 0.4)))).astype(float)
    coef, intercept, iterations = xf.platt(score, target)
    reference = LogisticRegression(C=1e6, tol=1e-12, max_iter=10000).fit(
        score.reshape(-1, 1), target
    )
    assert iterations < 50
    assert abs(coef - reference.coef_[0, 0]) < 1e-6
    assert abs(intercept - reference.intercept_[0]) < 1e-6


def small_data(n=800, seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.normal(size=(n, 6)).astype(np.float32)
    x[rng.random((n, 6)) < 0.05] = np.nan
    y = np.nan_to_num(x[:, 0]) * 2 - np.nan_to_num(x[:, 1]) + rng.normal(0, 0.5, n)
    return x, y


PARAMS = {
    "n_estimators": 40,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_child_weight": 2,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
}


@pytest.mark.parametrize("rate", [None, 0.85])
def test_booster_repeats_and_ignores_threads(rate):
    x, y = small_data()
    one = xf.Booster(PARAMS, 42, 0, rate, n_jobs=1).fit(x, y).predict(x)
    again = xf.Booster(PARAMS, 42, 0, rate, n_jobs=1).fit(x, y).predict(x)
    four = xf.Booster(PARAMS, 42, 0, rate, n_jobs=4).fit(x, y).predict(x)
    assert xf.array_digest(one) == xf.array_digest(again) == xf.array_digest(four)
    assert np.corrcoef(one, y)[0, 1] > 0.8


def test_row_sampling_changes_the_fit_and_classifier_is_probabilistic():
    x, y = small_data()
    full = xf.Booster(PARAMS, 42, 0, None).fit(x, y).predict(x)
    sampled = xf.Booster(PARAMS, 42, 0, 0.85).fit(x, y).predict(x)
    assert not np.array_equal(full, sampled)
    label = (y > 1).astype(float)
    weight = float((label == 0).sum() / label.sum())
    p = xf.Booster(PARAMS, 42, 3, 0.85, logistic=True, pos_weight=weight).fit(x, label).predict(x)
    assert np.all((p > 0) & (p < 1))
    assert p[label == 1].mean() > p[label == 0].mean() + 0.3


@pytest.fixture(scope="module")
def small_run():
    cfg = {**CFG, "seed": 42, "simulation": {**CFG["simulation"], "n_events": 1500}}
    frame, manifest = fmts_review.simulation(42, 0.2, "clipping", False, cfg)
    return cfg, frame, manifest


def test_run_dataset_matches_frozen_archive_layout(small_run):
    cfg, frame, manifest = small_run
    archives, report = xf.run_dataset("sim", frame, manifest, cfg)
    arrays = archives["sim_test"]
    shipped_path = "ml/artifacts/fmts_review/sim_structural_atom_mass0.2_drift0_seed42"
    with np.load(ROOT / f"{shipped_path}_test_predictions.npz") as shipped:
        assert set(arrays) == set(shipped.files)
    entry = report["archives"]["sim_test"]
    assert entry["array_sha256"]["y"] == xf.array_digest(arrays["y"])
    selection = report["selection"]
    assert tuple(selection["decision_parameters"]) in {
        (t, w, g)
        for t in cfg["hurdle_thresholds"]
        for w in cfg["blend_weights"]
        for g in (False, True)
    }
    assert selection["decision_keys"]["chosen"] <= selection["decision_keys"]["runner_up"]
    assert selection["old_mae_threshold"] == min(
        selection["old_threshold_curve"], key=selection["old_threshold_curve"].get
    )


def test_run_dataset_is_repeatable_and_thread_invariant(small_run):
    cfg, frame, manifest = small_run
    digests = {
        n_jobs: xf.run_dataset("sim", frame, manifest, cfg, n_jobs=n_jobs)[1]["archives"][
            "sim_test"
        ]["archive_sha256"]
        for n_jobs in (1, 4)
    }
    again = xf.run_dataset("sim", frame, manifest, cfg)[1]["archives"]["sim_test"]
    assert digests[1] == digests[4] == again["archive_sha256"]
    other = xf.run_dataset("sim", frame, manifest, cfg, variant="nosample")[1]
    assert other["archives"]["sim_test"]["archive_sha256"] != digests[1]


def test_refit_script_refuses_protected_output():
    import xplat_refit

    assert xplat_refit.protected(ROOT / "ml/artifacts/fmts_review/x.json")
    assert xplat_refit.protected(ROOT / "submissions/x.json")
    assert not xplat_refit.protected(ROOT / "experiments/xplat_windows.json")


def test_compare_flags_differences(tmp_path):
    import xplat_refit

    base = {"hashes": {"archives": {"a": {"archive_sha256": "1", "array_sha256": {"y": "1"}}}}}
    other = json.loads(json.dumps(base))
    other["hashes"]["archives"]["a"]["archive_sha256"] = "2"
    for name, payload in (("l.json", base), ("r.json", other), ("s.json", base)):
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")

    def run(right):
        sys.argv = ["x", "compare", "--left", str(tmp_path / "l.json"), "--right", str(right)]
        return xplat_refit.main()

    assert run(tmp_path / "s.json") == 0
    assert run(tmp_path / "r.json") == 1


def test_recorded_linux_ci_report_matches_windows_report():
    import xplat_refit

    windows = ROOT / "experiments/xplat_windows.json"
    linux = ROOT / "experiments/xplat_linux_ci.json"
    sys.argv = ["x", "compare", "--left", str(windows), "--right", str(linux)]
    assert xplat_refit.main() == 0
    sums = [
        json.loads(p.read_bytes())["summary"]["combined_archive_sha256"] for p in (windows, linux)
    ]
    assert sums[0] == sums[1]


def test_ols_slope_matches_frozen_lstsq_slope():
    from features import _slope

    rng = np.random.Generator(np.random.PCG64(11))
    for n in range(2, 25):
        times = np.sort(rng.uniform(2, 7, n))[::-1]
        values = rng.normal(0, 3, n) + 0.7 * times
        frozen, ours = _slope(values, times), xf.ols_slope(values, times)
        assert abs(ours - frozen) <= 1e-9 * max(1.0, abs(frozen))
    assert xf.ols_slope(np.array([1.0]), np.array([3.0])) == _slope(
        np.array([1.0]), np.array([3.0])
    )
    assert xf.ols_slope(np.ones(4), np.full(4, 2.0)) == 0.0
    with_nan = np.array([1.0, np.nan, 2.0])
    assert np.isnan(xf.ols_slope(with_nan, np.array([3.0, 2.0, 1.0])))
