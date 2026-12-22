import json
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest
import selector as s
from build_events import build_event_histories
from features import build_feature_table
from generate_synthetic import generate_synthetic_cdms
from validate import validate_cdm_frame

CFG, BASE = s.read_config()
RUNS = s.run_names(CFG)


@pytest.fixture(scope="module")
def saved():
    with np.load(s.ARRAYS / "events.npz", allow_pickle=False) as data:
        return data["event_id"], data["flux"]


@pytest.fixture(scope="module")
def recorded():
    return json.loads(s.OUTPUT.read_text(encoding="utf-8"))


def synthetic(n, rng, informative=True):
    """Direct is exact on atom events, guarded is exact off the atom."""
    atom = rng.random(n) < 0.6
    y = np.where(atom, -30.0, rng.uniform(-25, -8, n))
    probability = np.where(atom, rng.uniform(0.55, 1, n), rng.uniform(0, 0.45, n))
    if not informative:
        probability = rng.permutation(probability)
    persistence = np.where(rng.random(n) < 0.5, -30.0, -15.0)
    persistence[:5] = -5.0
    guarded = np.where(atom, -22.0, y)
    guarded[:5] = [-5.0, -7.0, -5.0, -6.0, -8.0]
    return {
        "event_id": np.arange(n),
        "y": y,
        "persistence": persistence,
        "guarded": guarded,
        "direct": np.where(atom, -29.0, y - 6),
        "raw_probability": probability,
        "atom_probability": probability,
        "scaling": rng.lognormal(3, 2, n),
    }


def parts_for(seed, informative=True):
    rng = np.random.default_rng(seed)
    return {
        name: synthetic(n, rng, informative)
        for name, n in (("selector", 800), ("calibration", 800), ("test", 1500))
    }


# Splits.


def test_id_blocks_partition_events_and_test_each_once():
    ids = np.random.default_rng(1).permutation(np.arange(5, 8298))
    tests = []
    for rotation in range(5):
        parts = s.id_blocks(ids, rotation, CFG["id_blocks"])
        s.check_partition(ids, parts)
        shares = {name: part.size / ids.size for name, part in parts.items()}
        expected = {
            "train": 0.45,
            "validation": 0.1,
            "selector": 0.1,
            "calibration": 0.15,
            "test": 0.2,
        }
        assert shares == pytest.approx(expected, abs=0.002)
        assert np.ptp(parts["test"]) == parts["test"].size - 1
        tests.append(parts["test"])
    joined = np.concatenate(tests)
    assert np.array_equal(np.sort(joined), np.sort(ids))


def test_flux_blocks_keep_ties_order_and_missing_values():
    rng = np.random.default_rng(2)
    ids, flux = np.arange(4000), rng.integers(66, 200, 4000).astype(float)
    flux[rng.random(4000) < 0.05] = np.nan
    for direction, sign in (("low_to_high", 1), ("high_to_low", -1)):
        parts = s.flux_blocks(ids, flux, direction, CFG["flux_blocks"])
        s.check_partition(ids, parts)
        assert set(ids[np.isnan(flux)]) <= set(parts["train"])
        ordered = [sign * flux[parts[n]] for n in CFG["flux_blocks"]["shares"]]
        for before, after in zip(ordered, ordered[1:], strict=False):
            # Strict, so no F10 value appears on both sides of a cut.
            assert np.nanmax(before) < np.nanmin(after)


@pytest.mark.parametrize("direction", CFG["flux_blocks"]["directions"])
def test_flux_blocks_ignore_share_key_order(saved, direction):
    ids, flux = saved
    config = CFG["flux_blocks"]
    reordered = {**config, "shares": dict(reversed(list(config["shares"].items())))}

    assert s.config_digest(config) == s.config_digest(reordered)
    before = s.flux_blocks(ids, flux, direction, config)
    after = s.flux_blocks(ids, flux, direction, reordered)
    assert before.keys() == after.keys()
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_partition_check_rejects_overlap_gaps_and_empty_blocks():
    ids = np.arange(4)
    for parts in (
        {"train": ids, "test": ids[:1]},
        {"train": ids[:2], "test": ids[3:]},
        {"train": ids, "test": ids[:0]},
    ):
        with pytest.raises(ValueError):
            s.check_partition(ids, parts)


# Leakage.


def test_only_training_and_guard_validation_outcomes_reach_the_models(monkeypatch):
    import fmts_review

    def spy(parts, cfg):
        for name, frame in parts.items():
            assert frame.y.isna().all() == (name not in ("train", "validation"))
        raise RuntimeError("seen")

    monkeypatch.setattr(fmts_review, "fit_systems", spy)
    frame = pd.DataFrame({"event_id": [1, 2], "y": [-30.0, -9.0], "risk": [-30.0, -8.0]})
    names = ("train", "validation", "selector", "calibration", "test", "official")
    with pytest.raises(RuntimeError, match="seen"):
        s.fit_run({name: frame for name in names}, BASE)
    assert frame.y.tolist() == [-30.0, -9.0]


def test_other_outcomes_never_change_a_fitted_model():
    """Refit with every selection, calibration and test outcome replaced."""
    rng = np.random.default_rng(3)
    n = 500
    risk = np.where(rng.random(n) < 0.5, -30.0, rng.uniform(-28, -4, n))
    frame = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "risk": risk,
            "max_risk_scaling": rng.lognormal(size=n),
            "y": np.where(rng.random(n) < 0.7, -30.0, np.clip(risk + 2, -29, -3)),
        }
    )
    names = ("train", "validation", "selector", "calibration", "test")
    parts = {name: frame.iloc[i::5].copy() for i, name in enumerate(names)}
    changed = {
        name: part if name in names[:2] else part.assign(y=-6.0) for name, part in parts.items()
    }
    small = {
        **BASE,
        "regressor": {**BASE["regressor"], "n_estimators": 10},
        "classifier": {**BASE["classifier"], "n_estimators": 10},
    }
    (rows, fitted), (rows2, fitted2) = s.fit_run(parts, small), s.fit_run(changed, small)
    for key in fitted:
        assert np.array_equal(fitted[key], fitted2[key])
    for name in names:
        for column in set(s.SAVED) - {"y"}:
            assert np.array_equal(rows[name][column], rows2[name][column])


def test_calibration_and_test_outcomes_never_change_a_choice_or_forecast():
    parts = parts_for(4)
    report, forecasts = s.evaluate(parts, BASE, {**CFG, "bootstrap": 20, "shuffles": 2})
    for name in ("calibration", "test"):
        parts[name]["y"] = np.random.default_rng(5).permutation(parts[name]["y"])
    again, forecasts2 = s.evaluate(parts, BASE, {**CFG, "bootstrap": 20, "shuffles": 2})
    assert again["choices"] == report["choices"]
    for name in s.POLICIES:
        assert np.array_equal(forecasts[name], forecasts2[name])


def test_implied_risk_and_scaling_ignore_messages_after_the_cutoff():
    raw = validate_cdm_frame(generate_synthetic_cdms(n_events=40, seed=7))
    changed = raw.copy()
    later = changed["time_to_tca"] < 2
    assert later.any()
    changed.loc[later, ["max_risk_estimate", "max_risk_scaling"]] = [-1.0, 500.0]
    first, second = (
        s.add_implied_risk(build_feature_table(build_event_histories(frame)))
        for frame in (raw, changed)
    )
    columns = ["implied_risk", "implied_margin", "max_risk_scaling"]
    pd.testing.assert_frame_equal(first[columns], second[columns])
    assert first["implied_risk"].notna().all()


def test_implied_risk_matches_a_numerical_maximum():
    k = np.geomspace(1e-3, 1e4, 400001)
    for half_m2, log_c in ((0.2, -5.0), (3.0, -4.0), (150.0, -2.0)):
        curve = log_c - np.log10(k) - half_m2 / k / np.log(10)
        best = int(curve.argmax())
        at_one = log_c - half_m2 / np.log(10)
        assert s.implied_risk(curve[best], k[best]) == pytest.approx(at_one, abs=2e-3)
    assert np.isnan(s.implied_risk([-5.0, -5.0], [0.0, np.nan])).all()


# Policies.


def test_grid_endpoints_reproduce_baselines():
    rows = parts_for(6)["test"]
    guarded, direct = rows["guarded"], s.candidate(rows, "safeguarded_direct")
    assert np.array_equal(s.blend(rows, 0.0), guarded)
    assert np.array_equal(s.blend(rows, 1.0), direct)
    for values in s.selector_scores(rows).values():
        assert np.array_equal(s.choose(rows, values, None), guarded)
        assert np.array_equal(s.choose(rows, values, 0.0), direct)
    levels = s.scaling_thresholds(rows, CFG["thresholds"])
    assert levels[0] == 0.0 and levels[-1] == rows["scaling"].max()


def test_last_atom_rule_follows_the_last_report_only():
    rows = parts_for(6)["test"]
    choices = s.fit_policies(rows, rows["y"], CFG)
    forecast = s.apply_policies(rows, choices)["last_atom_rule"]
    direct = (rows["persistence"] == -30) & ~s.safeguard(rows)
    assert np.array_equal(forecast, np.where(direct, rows["direct"], rows["guarded"]))


def test_ties_keep_the_simplest_rule():
    rows = parts_for(7)["selector"]
    rows["direct"] = rows["persistence"] = rows["guarded"]
    choices = s.fit_policies(rows, rows["y"], CFG)
    assert choices["global_selection"] == "persistence"
    assert choices["constant_blend"] == 0.0
    assert choices["hard_selector"] is None
    assert choices["last_atom_selector"] is None and choices["scaling_selector"] is None


def test_plug_in_threshold_equates_the_two_mae_lines():
    rows = parts_for(8)["selector"]
    y = rows["y"]
    mass = s.crossover_threshold(rows, y)
    atom = s.atom_mask(y)
    lines = [
        mass * np.abs(y - f)[atom].mean() + (1 - mass) * np.abs(y - f)[~atom].mean()
        for f in (rows["guarded"], s.candidate(rows, "safeguarded_direct"))
    ]
    assert 0 < mass < 1 and lines[0] == pytest.approx(lines[1])


@pytest.mark.parametrize("informative", [True, False])
def test_selector_wins_only_with_an_informative_probability(informative):
    parts = parts_for(9, informative)
    report, _ = s.evaluate(parts, BASE, {**CFG, "shuffles": 5})
    decision = s.decide(report["hard_selector_minus"], CFG["decision_rule"])
    assert decision["improvement_claimed"] is informative


@pytest.mark.parametrize(
    ("overall", "non_atom", "claimed"),
    [
        ([-2, -1], [-1, 1], True),
        ([-2, 0], [-1, 1], False),
        ([-2, -1], [0.1, 1], False),
        (None, [-1, 1], False),
    ],
)
def test_decision_rule(overall, non_atom, claimed):
    row = {"mae": {"ci95": overall}, "non_atom_mae": {"ci95": non_atom}}
    contrasts = dict.fromkeys(CFG["decision_rule"]["required_baselines"], row)
    assert s.decide(contrasts, CFG["decision_rule"])["improvement_claimed"] is claimed


def test_paired_contrast_uses_the_same_events_inside_each_stratum():
    y = np.array([-30.0, -30.0, -10.0, -30.0, -12.0])
    weights = s.resample([3, 2], 500, 42)
    assert all((w.sum(axis=1) == n).all() for w, n in zip(weights, (3, 2), strict=True))
    # A constant paired difference has no sampling error, whatever the shared error is.
    base = y + [1, 9, 3, 2, 5]
    result = s.paired_contrast(base + 1, base, y, weights)
    for metric in result.values():
        assert metric["difference"] == pytest.approx(1)
        assert metric["ci95"] == pytest.approx([1, 1])
    assert result["non_atom_mae"]["undefined_draws"] > 0
    # Match a direct event-level resample.
    first = y + [4, 0, 1, 7, 2]
    difference = np.abs(y - first) - np.abs(y - base)
    expected = [
        (w1 @ difference[:3] + w2 @ difference[3:]) / 5 for w1, w2 in zip(*weights, strict=True)
    ]
    observed = s.paired_contrast(first, base, y, weights)["mae"]["ci95"]
    assert observed == pytest.approx(np.quantile(expected, [0.025, 0.975]))


def test_shuffle_draws_stay_inside_their_block_and_match_the_retained_first_draw():
    rows = parts_for(10)["test"]
    choices = {"hard_selector": 0.5}
    cfg = {**CFG, "shuffles": 6}
    draws = s.shuffle_draws(rows, choices, cfg)
    assert len(draws) == 6
    _, detail = s.score_ablations(parts_for(10)["selector"], rows, choices, cfg)
    assert detail["shuffled_probability"]["repeats"] == 6
    assert detail["shuffled_probability"]["mean_mae"] == pytest.approx(
        np.mean([s.mae(rows["y"], draw) for draw in draws])
    )
    # Reproducible from the seed alone.
    again = s.shuffle_draws(rows, choices, cfg)
    assert all(np.array_equal(a, b) for a, b in zip(draws, again, strict=True))


def test_pooled_shuffle_permutes_within_each_block_before_pooling():
    # Block A holds only low probabilities and block B only high ones. A permutation inside a
    # block cannot move a high value into A, so A never picks direct and B always does. Pooling
    # first and permuting afterwards would mix them.
    rng = np.random.default_rng(11)
    folds = []
    for low in (True, False):
        rows = synthetic(300, rng)
        rows["persistence"][:] = -30.0
        rows["guarded"][:] = -20.0
        rows["direct"][:] = -25.0
        rows["y"] = rng.uniform(-28, -22, 300)
        rows["atom_probability"] = rng.uniform(0, 0.4, 300) if low else rng.uniform(0.6, 1, 300)
        folds.append((rows, {"hard_selector": 0.5}))
    cfg = {**CFG, "shuffles": 8}
    hard = np.concatenate([s.choose(rows, rows["atom_probability"], 0.5) for rows, _ in folds])
    result = s.pooled_shuffle(folds, hard, cfg)
    y = np.concatenate([rows["y"] for rows, _ in folds])
    per_fold = [s.shuffle_draws(rows, c, cfg) for rows, c in folds]
    expected = [np.mean(np.abs(y - np.concatenate([d[k] for d in per_fold]))) for k in range(8)]
    assert result["repeats"] == 8
    assert result["first_repeat_mae"] == pytest.approx(expected[0])
    assert result["mean_mae"] == pytest.approx(np.mean(expected))
    assert result["range"] == pytest.approx([min(expected), max(expected)])
    # Probabilities never cross a block, so the hard forecast and every shuffled one coincide.
    assert result["hard_selector_minus_shuffled"]["range"] == pytest.approx([0.0, 0.0])
    assert result["hard_selector_mae"] == pytest.approx(
        s.mae(np.concatenate([r["y"] for r, _ in folds]), hard)
    )
    # Nothing that reads as a ranking or an interval.
    assert not {"ci95", "wins", "better"} & set(json.dumps(result).split('"'))


def test_average_ranks_share_ties():
    assert s.average_ranks([5.0, 1.0, 5.0, 3.0, 5.0]).tolist() == [4.0, 1.0, 4.0, 2.0, 4.0]


def test_order_diagnostics_known_cases_missing_values_and_ties():
    ids = np.array([40, 10, 30, 20, 50])
    cfg = {**CFG, "bootstrap": 50}
    # Increasing in ID order, whatever the row order is.
    out = s.order_diagnostics(ids, {"v": np.array([4.0, 1.0, 3.0, 2.0, 5.0])}, cfg)["variables"][
        "v"
    ]
    assert out["spearman_with_id"]["rho"] == pytest.approx(1.0)
    assert out["lag1_in_id_order"]["pairs"] == 4
    decreasing = s.order_diagnostics(ids, {"v": np.array([2.0, 5.0, 3.0, 4.0, 1.0])}, cfg)
    assert decreasing["variables"]["v"]["spearman_with_id"]["rho"] == pytest.approx(-1.0)
    # Add-one rule: at most 1 / (draws + 1) when no shuffle is as extreme.
    assert out["spearman_with_id"]["permutation_p"] >= 1 / 51

    ids = np.arange(7)
    values = np.array([1.0, 2.0, np.nan, 3.0, 3.0, 1.0, 5.0])
    result = s.order_diagnostics(ids, {"v": values}, cfg)["variables"]["v"]
    known = np.isfinite(values)
    ranks = np.array([1.5, 3.0, np.nan, 4.5, 4.5, 1.5, 6.0])
    ranks[known] = [1.5, 3.0, 4.5, 4.5, 1.5, 6.0]
    assert (result["events"], result["missing"], result["distinct_values"]) == (7, 1, 4)
    expected_trend = np.corrcoef(np.arange(1, 7), ranks[known])[0, 1]
    assert result["spearman_with_id"]["rho"] == pytest.approx(expected_trend)
    # The missing value drops its two pairs and does not join its neighbours.
    pairs = [(0, 1), (3, 4), (4, 5), (5, 6)]
    first, second = (ranks[[i for i, _ in pairs]], ranks[[j for _, j in pairs]])
    assert result["lag1_in_id_order"]["pairs"] == 4
    assert result["lag1_in_id_order"]["rho"] == pytest.approx(np.corrcoef(first, second)[0, 1])


def test_order_diagnostics_are_reproducible_and_reject_degenerate_input():
    rng = np.random.default_rng(12)
    ids = rng.permutation(500)
    cfg = {**CFG, "bootstrap": 100}
    columns = {"v": rng.normal(size=500), "constant": np.full(500, 3.0)}
    first = s.order_diagnostics(ids, columns, cfg)
    assert first == s.order_diagnostics(ids, columns, cfg)
    assert first["consecutive_id_pairs"] == {"count": 499, "of": 499, "share": 1.0}
    flat = first["variables"]["constant"]
    assert flat["spearman_with_id"] == {"rho": None, "permutation_p": None}
    assert flat["lag1_in_id_order"]["rho"] is None
    # A strong trend has no equal or more extreme shuffle.
    trend = s.order_diagnostics(ids, {"v": ids * 1.0}, cfg)["variables"]["v"]
    assert trend["spearman_with_id"]["permutation_p"] == pytest.approx(1 / 101)
    with pytest.raises(ValueError, match="unique"):
        s.order_diagnostics(np.array([1, 1, 2]), {"v": np.arange(3.0)}, cfg)


# Saved evidence.


@pytest.mark.parametrize("name", [n + suffix for n in RUNS for suffix in ("", "_implied")])
def test_saved_run_matches_its_blocks_and_keeps_guarded_high_calls(name, saved):
    ids, flux = saved
    parts, _ = s.load_run(name, s.blocks_for(name.removesuffix("_implied"), ids, flux, CFG))
    choices = s.fit_policies(parts["selector"], parts["selector"]["y"], CFG)
    for rows in parts.values():
        high = rows["guarded"] >= -6
        for policy, forecast in s.apply_policies(rows, choices).items():
            if policy in s.SAFEGUARDED:
                assert np.array_equal(forecast >= -6, high)
                assert np.array_equal(forecast[high], rows["guarded"][high])


def test_implied_features_enter_only_the_ablation():
    for name in RUNS:
        with np.load(s.ARRAYS / f"{name}.npz") as plain:
            before = plain["features"].tolist()
        with np.load(s.ARRAYS / f"{name}_implied.npz") as extra:
            assert extra["features"].tolist() == before + ["implied_risk", "implied_margin"]
        assert not {"y", "event_id", "event_time"} & set(before)


def test_redraws_equal_the_shipped_arrays_and_detect_a_change():
    for seed in CFG["redraw_seeds"]:
        parts, _ = s.load_run(f"redraw_seed{seed}")
        s.check_shipped(parts, seed)
    parts["test"]["direct"][0] += 1e-3
    with pytest.raises(ValueError, match="direct differs"):
        s.check_shipped(parts, seed)


def test_report_replays_byte_for_byte(tmp_path):
    output = tmp_path / "selector.json"
    s.main(["--stage", "report", "--output", str(output)])
    assert output.read_bytes() == s.OUTPUT.read_bytes()


def test_report_rejects_another_configuration():
    with pytest.raises(ValueError, match="different configuration"):
        s.build_report({**CFG, "bootstrap": 10}, BASE)


@pytest.mark.parametrize(
    ("change", "message"),
    [("reverse", "test event IDs differ"), ("target", "test targets differ")],
)
def test_report_rejects_misaligned_implied_rows(tmp_path, monkeypatch, change, message):
    name = RUNS[0]
    for archive in ("events.npz", f"{name}.npz"):
        copyfile(s.ARRAYS / archive, tmp_path / archive)
    implied = f"{name}_implied.npz"
    with np.load(s.ARRAYS / implied, allow_pickle=False) as data:
        table = dict(data)
    test = np.flatnonzero(table["part"] == s.SAVED_PARTS.index("test"))
    if change == "reverse":
        for field in s.SAVED:
            table[field][test] = table[field][test[::-1]]
    else:
        table["y"][test[0]] += 1.0
    np.savez_compressed(tmp_path / implied, **table)
    monkeypatch.setattr(s, "ARRAYS", tmp_path)

    with pytest.raises(ValueError, match=message):
        s.build_report(CFG, BASE)


def test_recorded_headline_recomputes_from_the_arrays(recorded):
    pooled = recorded["id_blocks"]["pooled"]
    assert pooled["test"]["events"] == 8293 and pooled["test"]["high_events"] == 66
    errors = {name: [] for name in ("hard_selector", "constant_blend")}
    for rotation in range(5):
        parts, _ = s.load_run(f"id_rotation{rotation}")
        test = parts["test"]
        choices = recorded["id_blocks"]["rotations"][f"id_rotation{rotation}"]["choices"]
        high = np.maximum.reduce([test[k] for k in ("persistence", "guarded", "direct")]) >= -6
        w, threshold = choices["constant_blend"], choices["hard_selector"]
        mixed = w * test["direct"] + (1 - w) * test["guarded"]
        use = test["atom_probability"] >= (np.inf if threshold is None else threshold)
        picked = np.where(use, test["direct"], test["guarded"])
        for name, forecast in (("constant_blend", mixed), ("hard_selector", picked)):
            errors[name].append(np.abs(test["y"] - np.where(high, test["guarded"], forecast)))
    means = {name: np.concatenate(value).mean() for name, value in errors.items()}
    for name, value in means.items():
        assert pooled["policies"][name]["mae"] == pytest.approx(value, abs=1e-9)
    assert pooled["primary_contrast"]["difference"] == pytest.approx(
        means["hard_selector"] - means["constant_blend"], abs=1e-9
    )
    upper = {
        name: pooled["contrasts"]["hard_selector"][name]["mae"]["ci95"][1]
        for name in CFG["decision_rule"]["required_baselines"]
    }
    if any(value >= 0 for value in upper.values()):
        assert pooled["decision"]["improvement_claimed"] is False


def test_recorded_shuffle_and_order_diagnostics_recompute_from_the_arrays(recorded, saved):
    ids, flux = saved
    blocks = recorded["id_blocks"]
    rotations = [f"id_rotation{r}" for r in range(CFG["id_blocks"]["rotations"])]
    folds = []
    for name in rotations:
        parts, _ = s.load_run(name)
        folds.append((parts["test"], blocks["rotations"][name]["choices"]))
    # The recorded forecast of the hard selector is rebuilt from the saved choices alone.
    hard = np.concatenate([s.apply_policies(rows, c)["hard_selector"] for rows, c in folds])
    shuffle = blocks["pooled_shuffle"]
    assert shuffle["repeats"] == CFG["shuffles"] == 200
    assert (
        shuffle["first_repeat_mae"] == blocks["pooled"]["ablations"]["shuffled_probability"]["mae"]
    )
    assert s.rounded(s.pooled_shuffle(folds, hard, CFG)) == shuffle
    assert shuffle["range"][0] <= shuffle["mean_mae"] <= shuffle["range"][1]

    order = np.concatenate([rows["event_id"] for rows, _ in folds])
    y = np.concatenate([rows["y"] for rows, _ in folds])
    flux_by_id = flux[np.argsort(ids)][np.searchsorted(np.sort(ids), order)]
    expected = s.order_diagnostics(order, {"target": y, "f10": flux_by_id}, CFG)
    assert s.rounded(expected) == blocks["event_id_order"]
    assert blocks["event_id_order"]["variables"]["f10"]["missing"] == int(np.isnan(flux).sum())


def test_recorded_limits_do_not_claim_random_folds_or_independence(recorded):
    text = " ".join(recorded["limits"]).lower()
    assert "random fold" not in text
    assert "chronology or independence" in text
    assert "shuffle" in recorded["method"]["pooled_shuffle"]
    assert recorded["replay_environment"] == {"OPENBLAS_NUM_THREADS": "1"}
