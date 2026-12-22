import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# scripts/rt3_analyses.py is a wrapper with the module's name: put the module first.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml/src"))
import rt3_analyses as rt  # noqa: E402
import selector
from calibrate import split_conformal_quantile
from fmts_remedies import exact_esa


def rows(n, rng):
    y = np.where(rng.random(n) < 0.7, -30.0, rng.uniform(-29, 0, n))
    return {
        "event_id": np.arange(n),
        "y": y,
        "persistence": np.clip(y + rng.normal(0, 2, n), -30, 0),
        "guarded": np.clip(y + rng.normal(0, 1.5, n), -30, 0),
        "direct": np.clip(y + rng.normal(0, 3, n), -30, 0),
        "atom_probability": rng.random(n),
    }


def test_challenge_loss_matches_exact_esa():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = rows(400, rng)
        for name in ("persistence", "guarded", "direct"):
            expected = exact_esa(r["y"], r[name])["esa_loss"]
            got = rt.metric("esa_loss", r["y"], r[name])
            assert (expected is None and not np.isfinite(got)) or got == pytest.approx(expected)


def test_band_edges_follow_the_challenge_threshold():
    y = np.array([-30.0, -29.999, -10.0, -9.999, -6.0001, -6.0, 0.0])
    assert rt.band_index(y).tolist() == [0, 1, 1, 2, 2, 3, 3]


def test_identical_forecasts_give_a_degenerate_contrast():
    rng = np.random.default_rng(1)
    r = rows(300, rng)
    out = rt.event_bootstrap("mae", r["y"], r["guarded"], r["guarded"], np.zeros(300), rng)
    assert out["estimate"] == 0 and out["ci95"] == [0, 0] and out["p_two_sided"] == 1


def test_grid_contrast_estimate_is_the_refit_mean():
    rng = np.random.default_rng(2)
    r = rows(500, rng)
    first = np.stack([np.stack([r["guarded"] + 0.1 * (s + q) for q in range(3)]) for s in range(4)])
    second = np.broadcast_to(r["persistence"], first.shape)
    out = rt.grid_contrast("mae", r["y"], first, second, np.random.default_rng(3), draws=200)
    table = [
        [
            rt.metric("mae", r["y"], first[s, q]) - rt.metric("mae", r["y"], second[s, q])
            for q in range(3)
        ]
        for s in range(4)
    ]
    assert out["estimate"] == pytest.approx(np.mean(table))
    assert out["refits"]["of"] == 12
    lo, hi = out["fits_only"]["ci95"]
    assert np.min(table) - 1e-12 <= lo <= hi <= np.max(table) + 1e-12


def test_pooled_contrast_pools_blocks_per_seed():
    rng = np.random.default_rng(4)
    blocks, ys, a_all, b_all = [], [], [], []
    for _ in range(3):
        r = rows(400, rng)
        a = np.stack([r["guarded"], r["direct"]])
        b = np.stack([r["persistence"], r["persistence"]])
        blocks.append((r["y"], a, b, None))
        ys.append(r["y"])
        a_all.append(a)
        b_all.append(b)
    out = rt.pooled_contrast("esa_loss", blocks, np.random.default_rng(5), draws=100)
    y = np.concatenate(ys)
    for s in range(2):
        a = np.concatenate([x[s] for x in a_all])
        b = np.concatenate([x[s] for x in b_all])
        expected = rt.metric("esa_loss", y, a) - rt.metric("esa_loss", y, b)
        assert out["by_seed"][s] == pytest.approx(expected)


def test_bootstrap_is_reproducible_from_its_stream():
    rng = np.random.default_rng(6)
    r = rows(300, rng)
    grid = np.broadcast_to(r["guarded"], (2, 2, 300))
    base = np.broadcast_to(r["persistence"], (2, 2, 300))
    first = rt.grid_contrast("mae", r["y"], grid, base, rt.stream("nested_official"), draws=100)
    second = rt.grid_contrast("mae", r["y"], grid, base, rt.stream("nested_official"), draws=100)
    assert json.dumps(rt.clean(first)) == json.dumps(rt.clean(second))


def test_weighted_median_handles_infinity_and_zero_weights():
    values = np.array([[1.0, np.inf, 3.0, np.nan], [5.0, 1.0, 2.0, 0.0]])
    weights = np.array([[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 2.0]])
    assert rt.weighted_median(values, weights).tolist() == [3.0, 0.0]
    assert np.isnan(rt.weighted_median(values, np.ones_like(values))[0])


def test_margin_verdicts():
    def verdict(ci95, ci90):
        return rt.margin_verdict({"ci95": ci95, "ci90": ci90}, 0.05)

    assert verdict([-0.2, -0.01], [-0.18, -0.02])["superior"]
    assert verdict([0.01, 0.2], [0.02, 0.18])["shown_worse"]
    assert verdict([-0.04, 0.045], [-0.03, 0.04])["equivalent"]
    out = verdict([-0.3, 0.045], [-0.25, 0.04])
    assert out["non_inferior"] and not out["equivalent"]
    assert verdict([-0.3, 0.3], [-0.2, 0.2])["verdict"] == "inconclusive at this margin"


def test_decision_candidates_can_change_high_calls():
    r = {
        "persistence": np.array([-6.4, -5.0, -20.0]),
        "guarded": np.array([-25.0, -5.0, -20.0]),
        "direct": np.array([-25.0, -30.0, -5.5]),
        "atom_probability": np.array([0.1, 0.99, 0.1]),
    }
    c = rt.decision_candidates(r)
    assert c["call_add_-6.5"][0] == -6.0
    assert c["call_drop_0.95"][1] < -6.0
    assert c["direct_add"][2] == -5.5
    assert list(c)[0] == "guarded"


def test_selector_applies_without_outcomes():
    """Leakage: the fitted choice is applied to rows that carry no outcome at all."""
    rng = np.random.default_rng(7)
    selection = rows(500, rng)
    choice = rt.fit_decision_selector(selection)
    test = rows(500, rng)
    test.pop("y")
    assert rt.apply_decision_selector(test, choice).shape == (500,)


def test_finite_radius_needs_nine_events_at_alpha_point_one():
    assert rt.class_threshold(8, 0.1) <= 0
    assert rt.class_threshold(9, 0.1) == 1


def test_cv_plus_with_one_center_equals_pooled_split_conformal():
    rng = np.random.default_rng(9)
    folds = []
    for k in range(5):
        r = rows(600, rng)
        folds.append((r["event_id"] + 1000 * k, r["y"], r["persistence"]))
    test = rows(800, rng)
    centers = np.broadcast_to(test["persistence"], (5, 800))
    out = rt.cv_plus(folds, centers, test["y"], 0.1, with_sets=False)
    y = np.concatenate([f[1] for f in folds])
    residual = np.abs(y - np.concatenate([f[2] for f in folds]))
    group = rt.categories(y, -30, -6)
    test_group = rt.categories(test["y"], -30, -6)
    for g in range(3):
        q = split_conformal_quantile(residual[group == g], 0.1)
        where = test_group == g
        expected = np.abs(test["y"][where] - test["persistence"][where]) <= q
        assert np.array_equal(out["covered"][where], expected)


def test_cv_plus_covers_exchangeable_data():
    rng = np.random.default_rng(10)

    def draw(n):
        y = np.where(rng.random(n) < 0.5, -30.0, rng.uniform(-29, 0, n))
        return y

    folds, centers = [], []
    test_y = draw(3000)
    for k in range(5):
        shift = rng.normal(0, 0.3)
        y = draw(800)
        folds.append((np.arange(800) + 1000 * k, y, y + shift + rng.normal(0, 2, 800)))
        centers.append(test_y + shift + rng.normal(0, 2, 3000))
    out = rt.cv_plus(folds, np.array(centers), test_y, 0.1)
    for g in range(3):
        where = out["group"] == g
        assert out["covered"][where].mean() >= 0.8
    assert out["review"].shape == (3000,)


def test_out_of_fold_residuals_reject_an_event_in_two_folds():
    """Leakage: each event may contribute one residual, from the model that never saw it."""
    y = np.array([-30.0, -10.0])
    with pytest.raises(ValueError, match="two out-of-fold"):
        rt.oof_residuals([(np.array([1, 2]), y, y), (np.array([2, 3]), y, y)])


def test_rotation_test_blocks_partition_and_never_train():
    """Leakage: every event is tested in exactly one rotation and never trains that model."""
    cfg, _ = selector.read_config()
    with np.load(selector.ARRAYS / "events.npz", allow_pickle=False) as data:
        ids, flux = data["event_id"], data["flux"]
    tested = []
    for r in range(rt.ROTATIONS):
        parts = selector.blocks_for(f"id_rotation{r}", ids, flux, cfg)
        fitted = np.concatenate([parts["train"], parts["validation"]])
        assert not np.isin(parts["test"], fitted).any()
        tested.append(parts["test"])
    tested = np.concatenate(tested)
    assert np.unique(tested).size == tested.size == ids.size


def test_sweep_set_measure_and_domain():
    residuals = [(0, np.array([2, 2, 2]), np.array([1.0, 2.0, 3.0]))]
    centers = np.zeros((1, 1))
    measure, nonempty = rt.sweep_set(residuals, centers, 2, 2, (-10.0, 10.0))
    assert measure[0] == pytest.approx(4.0) and nonempty[0]
    measure, _ = rt.sweep_set(residuals, centers, 2, 2, (0.0, 10.0))
    assert measure[0] == pytest.approx(2.0)
    measure, nonempty = rt.sweep_set(residuals, centers, 2, 4, (-10.0, 10.0))
    assert measure[0] == 0 and not nonempty[0]


def test_holm_and_bh_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert rt.holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert rt.benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_clopper_pearson_eight_of_nine():
    lo, hi = rt.clopper_pearson(8, 9)
    assert lo == pytest.approx(0.5175, abs=1e-4)
    assert hi == pytest.approx(0.975 ** (1 / 9))


def test_linear_tobit_recovers_a_censored_line():
    rng = np.random.default_rng(11)
    x = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    latent = -24 + 4 * x.a - 2 * x.b + rng.normal(0, 3, 2000)
    y = np.maximum(latent, -30.0).to_numpy()
    model = rt.LinearTobit().fit(x, y)
    assert model.converged
    slope = model.theta[1:3] / model.scaler.scale_
    assert slope == pytest.approx([4, -2], abs=0.25)
    assert np.exp(model.theta[-1]) == pytest.approx(3, abs=0.3)


def synthetic_parts(rng, n=240):
    frames = {}
    for i, name in enumerate(("train", "validation", "test", "official")):
        y = np.where(rng.random(n) < 0.6, -30.0, rng.uniform(-28, -2, n))
        frames[name] = pd.DataFrame(
            {
                "event_id": np.arange(n) + i * n,
                "y": y,
                "risk": np.clip(y + rng.normal(0, 2, n), -30, 0),
                "f1": rng.normal(size=n),
                "f2": rng.normal(size=n),
            }
        )
    return frames


def test_censored_fit_never_reads_withheld_outcomes():
    """Leakage: changing test and official outcomes leaves every censored forecast unchanged."""
    pytest.importorskip("xgboost")
    _, base = selector.read_config()
    base = {**base, "seed": 42, "regressor": {**base["regressor"], "n_estimators": 15}}
    parts = synthetic_parts(np.random.default_rng(12))
    changed = {k: v.copy() for k, v in parts.items()}
    for name in ("test", "official"):
        changed[name]["y"] = changed[name]["y"].sample(frac=1, random_state=0).to_numpy()
    first, meta1 = rt.fit_censored(selector.withhold(parts, ("train", "validation")), base)
    second, meta2 = rt.fit_censored(selector.withhold(changed, ("train", "validation")), base)
    assert meta1["chosen"] == meta2["chosen"]
    for name in first:
        for part in ("test", "official"):
            assert np.array_equal(first[name][part], second[name][part])
    # Withheld outcomes really are blank, so a read would give NaN, not a number.
    assert selector.withhold(parts, ("train",))["test"].y.isna().all()


def test_clean_drops_non_finite_values():
    assert rt.clean(
        {"a": float("inf"), "b": np.float64(0.12345678901234), "c": (np.int64(2),)}
    ) == {
        "a": "inf",
        "b": 0.123456789,
        "c": [2],
    }


def _recorded_numpy():
    try:
        return json.loads(rt.OUTPUT.read_text(encoding="utf-8"))["report_environment"]["numpy"]
    except (OSError, ValueError, KeyError):
        return None


@pytest.mark.skipif(
    not (rt.CACHE / "manifest.json").exists() or not rt.OUTPUT.exists(),
    reason="needs the cached refits from --stage fit and the recorded report",
)
@pytest.mark.skipif(
    _recorded_numpy() != np.__version__,
    reason="the recorded report was made with another NumPy; its bytes depend on the build",
)
def test_recorded_report_replays_byte_for_byte(tmp_path):
    out = tmp_path / "replay.json"
    rt.write_report(rt.build_report(rt.CACHE), out)
    assert out.read_bytes() == rt.OUTPUT.read_bytes()
