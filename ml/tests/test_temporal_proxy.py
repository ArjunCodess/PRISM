import json

import numpy as np
import pandas as pd
import pytest
import temporal_proxy as tp
from generate_synthetic import generate_synthetic_cdms
from validate import validate_cdm_frame

BASE = json.loads(tp.BASE_CONFIG.read_text(encoding="utf-8"))
CFG = {
    **BASE,
    "seed": 42,
    "regressor": {**BASE["regressor"], "n_estimators": 8},
    "classifier": {**BASE["classifier"], "n_estimators": 8},
}


@pytest.fixture(scope="module")
def raw():
    frame = validate_cdm_frame(generate_synthetic_cdms(n_events=120, seed=11))
    # The synthetic generator has no -30 atom, so give half of the events one from T-3.5 on.
    atom = (frame["event_id"] % 2 == 0) & (frame["time_to_tca"] < 3.5)
    frame.loc[atom, "risk"] = -30.0
    return frame


# Forward splits.


def test_forward_split_is_strictly_ordered_and_partitions_every_event():
    rng = np.random.default_rng(0)
    ids = np.arange(500)
    key = rng.normal(size=500)
    parts = tp.forward_split(ids, key)
    ranges = tp.check_forward_order(ids, key, parts)
    assert ranges["train"][1] < ranges["validation"][0]
    assert ranges["validation"][1] < ranges["test"][0]
    assert sorted(np.concatenate(list(parts.values())).tolist()) == ids.tolist()
    sizes = [parts[name].size for name in tp.PARTS]
    assert sizes == pytest.approx([300, 100, 100], abs=2)


def test_forward_split_depends_on_the_key_only_not_on_event_order_or_labels():
    rng = np.random.default_rng(1)
    ids, key = np.arange(200), rng.normal(size=200)
    first = tp.forward_split(ids, key)
    shuffled = rng.permutation(200)
    second = tp.forward_split(ids[shuffled], key[shuffled])
    for name in tp.PARTS:
        assert np.array_equal(first[name], second[name])


def test_ties_stay_together_and_missing_keys_train():
    ids = np.arange(100)
    key = np.repeat(np.arange(20, dtype=float), 5)
    key[:7] = np.nan
    parts = tp.forward_split(ids, key)
    where = {i: name for name in tp.PARTS for i in parts[name].tolist()}
    for value in np.unique(key[np.isfinite(key)]):
        assert len({where[i] for i in ids[key == value].tolist()}) == 1
    assert all(where[i] == "train" for i in range(7))
    tp.check_forward_order(ids, key, parts)


def test_overlap_or_unordered_parts_are_rejected():
    ids, key = np.arange(30), np.arange(30, dtype=float)
    parts = tp.forward_split(ids, key)
    leaked = {**parts, "test": np.sort(np.append(parts["test"], parts["train"][0]))}
    with pytest.raises(ValueError, match="leakage"):
        tp.check_forward_order(ids, key, leaked)
    swapped = {"train": parts["test"], "validation": parts["validation"], "test": parts["train"]}
    with pytest.raises(ValueError, match="strictly earlier"):
        tp.check_forward_order(ids, key, swapped)
    with pytest.raises(ValueError, match="unique"):
        tp.forward_split([1, 1, 2], [0.0, 1.0, 2.0])


def test_reverse_key_swaps_the_ends():
    ids, key = np.arange(100), np.arange(100, dtype=float)
    forward, reverse = tp.forward_split(ids, key), tp.forward_split(ids, -key)
    assert forward["train"].max() < forward["test"].min()
    assert reverse["train"].min() > reverse["test"].max()


def test_random_reference_is_seeded_and_disjoint():
    ids = np.arange(400)
    first, again, other = (tp.random_split(ids, s) for s in (42, 42, 43))
    for name in tp.PARTS:
        assert np.array_equal(first[name], again[name])
    assert not np.array_equal(first["test"], other["test"])
    tp.check_partition(ids, first)


# The pre-cutoff-only task.


def test_shifted_task_ignores_every_message_after_the_cutoff(raw):
    changed = raw.copy()
    after = changed["time_to_tca"] < tp.CUTOFF_DAYS
    assert after.any()
    numeric = changed.select_dtypes("number").columns.difference(["event_id", "time_to_tca"])
    changed.loc[after, numeric] = 123456.0
    first, horizon = tp.shifted_task(raw, 4.0)
    second, _ = tp.shifted_task(changed, 4.0)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) > 0
    assert (horizon > 0).all()
    # The real task, by contrast, does read the final message after the cutoff.
    real_first, _ = tp.real_task(raw)
    real_second, _ = tp.real_task(changed)
    assert not real_first["y"].equals(real_second["y"])


def test_shifted_label_is_the_last_pre_cutoff_message_and_never_later(raw):
    table, _ = tp.shifted_task(raw, 4.0)
    visible = raw[raw["time_to_tca"] >= tp.CUTOFF_DAYS]
    last = visible.sort_values("time_to_tca").groupby("event_id").first()
    joined = table.set_index("event_id")
    assert np.allclose(joined["y"], last.loc[joined.index, "risk"])
    snapshot = visible[visible["time_to_tca"] >= 4.0]
    latest = snapshot.sort_values("time_to_tca").groupby("event_id").first()
    assert np.allclose(joined["risk"], latest.loc[joined.index, "risk"])
    # Snapshot strictly earlier than label for every row.
    assert (table["hours_before_cutoff"] >= 0).all()


def test_shifted_task_matches_the_real_task_on_the_real_columns(raw):
    real, _ = tp.real_task(raw)
    shifted, _ = tp.shifted_task(raw, 4.0)
    assert set(real.columns) == set(shifted.columns)


def test_earlier_origin_must_precede_the_cutoff(raw):
    with pytest.raises(ValueError, match="precede"):
        tp.shifted_task(raw, 2.0)


def test_visible_table_rejects_late_messages(raw):
    visible = tp.pre_cutoff_visible(raw)
    assert visible["time_to_tca"].min() >= tp.CUTOFF_DAYS
    assert len(visible) < len(raw)


# Chronology diagnostic.


def test_diagnostic_flags_a_calendar_smooth_covariate_and_not_a_shuffled_one():
    rng = np.random.default_rng(3)
    ids = np.arange(1500)
    smooth = 150 - ids / 15 + rng.normal(0, 0.2, ids.size)
    shuffled = rng.permutation(smooth)
    result = tp.chronology_diagnostic(ids, {"smooth": smooth, "shuffled": shuffled}, 300, 42)
    assert result["smooth"]["ratio_to_permutation_mean"] < 0.1
    assert result["smooth"]["one_sided_p_smoother_than_random"] < 0.01
    assert abs(result["smooth"]["spearman_with_event_id"]) > 0.9
    assert 0.9 < result["shuffled"]["ratio_to_permutation_mean"] < 1.1
    assert result["shuffled"]["one_sided_p_smoother_than_random"] > 0.05


def test_diagnostic_uses_id_order_not_row_order_and_skips_missing_values():
    ids = np.array([3, 1, 2, 0])
    values = np.array([3.0, 1.0, np.nan, 0.0])
    result = tp.chronology_diagnostic(ids, {"v": values}, 20, 1)
    assert result["v"]["events"] == 3
    # Sorted by ID the known values are 0, 1, 3, so adjacent mean difference is 1.5.
    assert result["v"]["adjacent_mean_abs_difference"] == pytest.approx(1.5)


# Scoring and the byte-reproducible report.


def test_bootstrap_is_seeded_paired_and_zero_for_identical_forecasts():
    rng = np.random.default_rng(5)
    y = np.where(rng.random(300) < 0.5, -30.0, rng.uniform(-12, -3, 300))
    risk = y + rng.normal(0, 2, 300)
    forecasts = {"persistence": risk, "direct": risk, "policy": risk.copy()}
    first = tp.bootstrap(y, forecasts, 50, 42)
    again = tp.bootstrap(y, forecasts, 50, 42)
    assert first == again
    assert first["difference_from_persistence"]["policy"]["mae"]["ci95"] == [0.0, 0.0]
    assert first["difference_from_persistence"]["policy"]["esa_loss"]["ci95"] == [0.0, 0.0]
    assert tp.bootstrap(y, forecasts, 50, 43) != first


def test_bootstrap_counts_draws_where_the_challenge_loss_is_undefined():
    y = np.array([-30.0] * 40 + [-3.0])
    good = y.copy()
    bad = np.full(41, -20.0)
    result = tp.bootstrap(y, {"persistence": bad, "policy": good}, 200, 7)
    band = result["models"]["persistence"]["esa_loss"]
    assert band["undefined_draws"] > 0
    assert band["valid_draws"] + band["undefined_draws"] == 200


def test_score_reports_point_values_with_intervals(raw):
    table, _ = tp.real_task(raw)
    y = table["y"].to_numpy()
    predictions = {
        "persistence": table["risk"].to_numpy(),
        "direct": np.full(y.size, -20.0),
        "decision_hurdle": 0.5 * table["risk"].to_numpy() - 15.0,
    }
    report = tp.score(y, predictions, CFG, 40, 42)
    assert report["events"] == len(y)
    low, high = report["policy_minus_persistence"]["mae"]["ci95"]
    assert low <= high
    assert report["models"]["persistence"]["mae"] == pytest.approx(
        np.mean(np.abs(y - table["risk"].to_numpy()))
    )


def test_covariate_smoothness_separates_slow_from_fast_covariates():
    rng = np.random.default_rng(2)
    events = np.repeat(np.arange(60), 10)
    level = np.repeat(rng.normal(100, 20, 60), 10)
    frame = pd.DataFrame(
        {
            "event_id": events,
            "slow": level + rng.normal(0, 0.1, events.size),
            "fast": rng.normal(100, 20, events.size),
        }
    )
    result = tp.covariate_smoothness(frame, ["slow", "fast"])
    assert result["slow"]["within_over_between"] < 0.05
    assert result["fast"]["within_over_between"] > 0.5


def test_lead_time_run_scores_the_real_task_and_a_same_task_control(raw):
    table, _ = tp.real_task(raw)
    id_parts = tp.random_split(table["event_id"].to_numpy(), 42)
    cfg = {**CFG, "hurdle_thresholds": [0.15, 0.5], "blend_weights": [0.5, 1.0]}
    run = tp.lead_time_run(raw, table, id_parts, cfg, 4.0)
    assert run["test"]["events"] == id_parts["test"].size
    assert 0 < run["same_task_test"]["events"] <= id_parts["test"].size
    assert run["latest_message_used_days_to_tca"] >= tp.CUTOFF_DAYS
    summary = tp.summarize({"lead_time_4d": run})
    assert set(summary) == {"lead_time_4d", "lead_time_4d_same_task_control"}


def synthetic_report(raw):
    table, _ = tp.real_task(raw)
    ids = table["event_id"].to_numpy()
    parts = tp.forward_split(ids, ids.astype(float))
    cfg = {**CFG, "hurdle_thresholds": [0.15, 0.5], "blend_weights": [0.5, 1.0]}
    run = tp.run_ordering(table, parts, cfg, "synthetic", {})
    return json.loads(tp.dumps({"run": run}))


def test_pipeline_is_byte_reproducible_and_trains_only_on_earlier_events(raw):
    first, second = synthetic_report(raw), synthetic_report(raw)
    assert tp.dumps(first) == tp.dumps(second)
    run = first["run"]
    table, _ = tp.real_task(raw)
    parts = tp.forward_split(table["event_id"], table["event_id"].astype(float))
    assert parts["train"].max() < parts["validation"].min()
    assert parts["validation"].max() < parts["test"].min()
    assert run["parts"]["test"]["mean_event_id"] > run["parts"]["train"]["mean_event_id"]
    assert run["test"]["policy_minus_persistence"]["mae"]["ci95"] is not None


def test_report_text_has_no_timestamp_or_absolute_path(raw):
    text = tp.dumps(synthetic_report(raw))
    assert text.endswith("\n")
    assert "\r" not in text
    assert str(tp.ROOT) not in text


def test_output_inside_protected_directories_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        tp.main(["--output", str(tp.ROOT / "ml/artifacts/temporal_proxy.json")])


# The recorded report, when it has been generated.


@pytest.fixture(scope="module")
def recorded():
    if not tp.OUTPUT.exists():
        pytest.skip("experiments/temporal_proxy.json not generated")
    return json.loads(tp.OUTPUT.read_text(encoding="utf-8"))


def test_recorded_runs_are_labelled_and_ordered(recorded):
    runs = recorded["runs"]
    assert recorded["chronological_data"] is False
    assert {"random_reference", "event_id_forward", "event_id_reverse"} <= set(runs)
    for name, run in runs.items():
        if name.startswith(("event_id", "f3m")):
            assert run["chronological"] == "NOT chronological"
            ranges = run["key_ranges"]
            assert ranges["train"][1] < ranges["validation"][0]
            assert ranges["validation"][1] < ranges["test"][0]
        if name.startswith("lead_time"):
            assert run["latest_message_used_days_to_tca"] >= run["cutoff_days"]
    assert sum(run.get("primary", False) for run in runs.values()) == 1


def test_recorded_intervals_contain_their_point_estimates(recorded):
    for run in recorded["runs"].values():
        test = run["test"]
        for name, model in test["models"].items():
            low, high = model["mae_ci95"]
            assert low <= model["mae"] <= high, name
        for key in ("policy_minus_persistence", "direct_minus_persistence"):
            mae = test[key]["mae"]
            assert mae["ci95"][0] <= mae["ci95"][1]
            assert mae["valid_draws"] == recorded["config"]["bootstrap_draws"]


def test_recorded_report_matches_the_current_source_and_inputs(recorded):
    hashes = recorded["source_sha256_lf"]
    assert hashes["ml/src/temporal_proxy.py"] == tp.sha256_lf(tp.ROOT / "ml/src/temporal_proxy.py")
    assert hashes["ml/src/fmts_review.py"] == tp.sha256_lf(tp.ROOT / "ml/src/fmts_review.py")
    assert hashes["experiments/fmts_review.json"] == tp.sha256_lf(tp.BASE_CONFIG)
    assert recorded["config"] == tp.CONFIG
    raw = tp.ROOT / "data/raw/train_data.zip"
    if raw.exists():
        assert recorded["inputs_sha256"]["train_data.zip"] == tp.sha256(raw)


def test_recorded_report_is_canonical_text(recorded):
    data = tp.OUTPUT.read_bytes()
    assert b"\r" not in data
    assert data == tp.dumps(recorded).encode("utf-8")


def test_summary_is_copied_from_the_runs(recorded):
    assert recorded["summary"] == tp.summarize(recorded["runs"])
    for name in ("random_reference", "lead_time_4d", "event_id_forward", "f3m_high_to_low"):
        assert name in recorded["summary"]
    assert "lead_time_4d_same_task_control" in recorded["summary"]


def test_documentation_quotes_the_recorded_numbers(recorded):
    doc = (tp.ROOT / "docs/TEMPORAL_PROXY.md").read_text(encoding="utf-8")
    summary = recorded["summary"]
    primary = summary["lead_time_4d"]
    low, high = primary["mae_ci95"]
    assert f"{primary['mae_difference']:+.3f} [{low:+.3f}, {high:+.3f}]" in doc
    assert f"{summary['lead_time_4d_same_task_control']['mae_difference']:+.3f}" in doc
    for name, row in summary.items():
        if name.startswith("random_reference"):
            assert f"{row['mae_difference']:+.3f} [" in doc, name
    ratio = recorded["chronology_diagnostic"]["F3M"]["ratio_to_permutation_mean"]
    assert f"{ratio:.3f}" in doc
    assert tp.sha256(tp.OUTPUT) in doc
    # Every challenge-loss difference is at or above zero, as the text says.
    assert min(row["esa_loss_difference"] for row in summary.values()) >= 0
    assert "NOT chronological" not in doc
    assert "not chronological" in doc
