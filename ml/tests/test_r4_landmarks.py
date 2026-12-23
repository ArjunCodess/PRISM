"""Landmark forecasts (round 4, WP4). Invented data only; no ESA file is read."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import r4_cascade
import r4_data
import r4_history
import r4_landmarks as L
import r4_metrics as M
import r4_protocol as P

HOURS = (96, 72, 48, 36, 24)


def spread_frame(n_events=300, seed=0):
    """The synthetic fixture with report times spread over the whole week."""
    rng = np.random.default_rng(seed)
    base = r4_data.synthetic_cdm_frame(n_events, seed)
    rows = []
    for event_id, group in base.groupby("event_id"):
        times = np.r_[rng.uniform(2.0, 7.0), rng.uniform(0.05, 0.95), rng.uniform(0.05, 7.0, 6)]
        times = np.sort(times)[::-1]
        level = group["risk"].iloc[-1]
        template = group.iloc[0].to_dict()
        for time in times:
            risk = -30.0 if level <= -30 else float(min(level + rng.normal(0, 0.4), -2.0))
            rows.append(template | {"event_id": event_id, "time_to_tca": time, "risk": risk})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def config():
    result = L.load_config()
    result["bootstrap"] = {"draws": 200, "seed": 42}
    return result


def small_candidates(config):
    """The real procedures, the ordered-history grid cut to one learner to keep tests fast."""
    history = r4_history.load_config()
    history["learners"] = {"logistic": history["learners"]["logistic"][1:2]}
    history["family_learners"]["ordered_history"] = ["logistic"]
    return L.candidates(config, history_config=history)


@pytest.fixture(scope="module")
def frame():
    return spread_frame()


@pytest.fixture(scope="module")
def study(frame, config):
    populations = L.landmark_populations(frame, HOURS)
    folds = L.cohort_folds(populations)
    procedures = small_candidates(config)
    landmarks = {h: L.run_landmark(h, populations[h], folds, procedures) for h in HOURS}
    return populations, folds, landmarks


def test_frozen_config_matches_the_implementation(config):
    assert config["landmarks_hours"] == list(HOURS)
    assert [c.procedure for c in L.candidates(config)] == config["procedures"]
    assert config["procedures"][1] == r4_cascade.PRIMARY
    for challenger, comparator in config["contrasts"]:
        assert {challenger, comparator} <= set(config["procedures"])


def test_every_forecast_precedes_its_target(study):
    populations, _, _ = study
    for h, population in populations.items():
        assert (population.labels.target_time_to_tca < h / 24).all()
        assert all((history.time_to_tca >= h / 24).all() for history in population.histories)


def test_a_target_issued_before_the_landmark_is_refused(study):
    population = study[0][24]
    labels = P.DevelopmentLabels(
        population.event_ids,
        population.labels.final_risk,
        np.full(len(population), 1.5),
    )
    with pytest.raises(ValueError, match="before the 1.0 day landmark"):
        L.check_issued_before_target(P.Population(population.histories, labels))


def test_cohorts_are_nested_and_each_event_keeps_its_fold(study):
    populations, folds, landmarks = study
    for earlier, later in zip(HOURS[:-1], HOURS[1:], strict=True):
        assert np.isin(populations[earlier].event_ids, populations[later].event_ids).all()
    fold_of = {e: number for number, fold in enumerate(folds) for e in fold.tolist()}
    for landmark in landmarks.values():
        assert [fold_of[e] for e in landmark.event_id.tolist()] == landmark.fold.tolist()


def test_reports_after_the_landmark_do_not_change_its_forecasts(frame, config, study):
    altered = frame.copy()
    final = altered.groupby("event_id")["time_to_tca"].transform("min")
    future = (altered["time_to_tca"] < 3.0) & (altered["time_to_tca"] > final)
    assert future.sum() > 100
    altered.loc[future, ["risk", "miss_distance", "max_risk_estimate"]] = [-2.0, 5.0, -2.0]
    populations = L.landmark_populations(altered, (72,))
    again = L.run_landmark(72, populations[72], study[1], small_candidates(config))
    for name, forecast in study[2][72].forecast.items():
        np.testing.assert_array_equal(again.forecast[name], forecast)
        np.testing.assert_array_equal(again.ranking[name], study[2][72].ranking[name])


def test_call_values():
    latest = np.array([-30.0, -6.4, -5.0, -6.4, -5.0])
    called = np.array([False, False, False, True, True])
    np.testing.assert_allclose(L.call_values(latest, called), [-30.0, -6.4, -6.001, -6.0, -5.0])


def test_history_features_are_finite_and_use_the_history_only(study):
    population = study[0][48]
    matrix = L.feature_matrix(population.histories)
    assert matrix.shape == (len(population), len(L.FEATURES))
    assert np.isfinite(matrix).all()
    age = matrix[:, L.FEATURES.index("message_age_days")]
    assert (age >= 0).all()


def test_review_share_agrees_with_the_common_scorer():
    rng = np.random.default_rng(1)
    y = np.where(rng.random(500) < 0.1, -5.0, -30.0)
    score = np.round(rng.random(500), 1)  # many ties
    fold = rng.integers(0, 5, 500)
    share = L.review_share(score, fold, 0.05)
    expected = M.review_found(y, score, fold, 0.05)
    assert share.sum() == pytest.approx(expected["reviewed"])
    assert share[y >= -6].sum() == pytest.approx(expected["found"])


@pytest.mark.parametrize("stratified", [True, False])
def test_found_change_matches_the_common_scorer(study, config, stratified):
    landmark = study[2][72]
    y, fold = landmark.y, landmark.fold
    before, after = landmark.ranking["persistence"], landmark.ranking["compact_history"]
    expected = M.compare_found(y, after, before, fold, 0.05, 200, 42)
    got = L.found_change(y, before, after, fold, config, stratified)
    expected = expected["stratified" if stratified else "unstratified"]
    assert got == {"estimate": expected["estimate"], "ci": expected["ci"]}


def test_pair_report_splits_events_and_leaves_unchanged_inputs_alone(study, config):
    populations, _, landmarks = study
    common = populations[96].event_ids
    report = L.pair_report(landmarks[72], landmarks[48], common, config)
    new, none = report["with_new_report"], report["without_new_report"]
    assert new["events"] + none["events"] == report["events"] == common.size
    assert new["positives"] + none["positives"] == report["positives"]
    persistence = report["procedures"]["persistence"]["without_new_report"]
    assert persistence["before"] == persistence["after"]
    assert set(persistence["switches"].values()) == {0}
    for entry in report["procedures"].values():
        for key in ("tp", "fp", "calls"):
            parts = sum(
                entry[g][key]["estimate"] for g in ("with_new_report", "without_new_report")
            )
            assert parts == pytest.approx(entry["all"][key]["estimate"])


def test_waiting_nowhere_changes_nothing(study, config):
    landmark = study[2][72]
    report = L.pair_report(landmark, landmark, landmark.event_id, config)
    assert report["with_new_report"]["events"] == 0
    for entry in report["procedures"].values():
        assert entry["with_new_report"] is None
        assert entry["all"]["tp"]["estimate"] == 0 and entry["all"]["fp"]["ci"] == [0, 0]
        assert entry["all"]["loss_verdict"] == "no demonstrated change"


def test_composition_adds_up(study, config):
    populations, _, landmarks = study
    report = L.composition_report(landmarks[96], landmarks[72], populations[96].event_ids, config)
    assert report["events_added"] == len(populations[72]) - len(populations[96])
    for entry in report["procedures"].values():
        total, same, rest = (
            entry[k]["estimate"] for k in ("total", "same_events", "cohort_composition")
        )
        if np.isfinite(total):
            assert total == pytest.approx(same + rest)


def test_script_runs_end_to_end_and_replays_the_same_numbers(frame, config):
    spec = importlib.util.spec_from_file_location("r4_horizons", P.ROOT / "scripts/r4_horizons.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    outputs = []
    for _ in range(2):
        results, arrays, hazard_arrays = script.analyse(frame, config, small_candidates(config))
        document = M.json_safe(script.rounded({"config": config} | results))
        text = json.dumps(document, sort_keys=True, allow_nan=False)
        outputs.append((text, script.npz_bytes(arrays), script.npz_bytes(hazard_arrays)))
    assert outputs[0] == outputs[1]
    report = script.render_report(json.loads(outputs[0][0]))
    assert "infeasible" in report and "Common cohort" in report
