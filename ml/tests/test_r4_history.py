import copy

import numpy as np
import pytest
import r4_data
import r4_history as H
import r4_metrics as M
import r4_protocol as P

FAMILIES = tuple(H.load_config()["families"])


@pytest.fixture(scope="module")
def frame():
    return r4_data.synthetic_cdm_frame(500, seed=1)


@pytest.fixture(scope="module")
def population(frame):
    return r4_data.population_from_frame(frame)


@pytest.fixture(scope="module")
def small_config():
    config = copy.deepcopy(H.load_config())
    config["learners"] = {
        "logistic": config["learners"]["logistic"][1:2],
        "hgb": [dict(config["learners"]["hgb"][0], max_iter=20, min_samples_leaf=10)],
    }
    config["sequence"]["kernels"] = 10
    return config


def history(times, risks, event_id=7, horizon=2.0, **extra):
    columns = ["time_to_tca", "risk", *extra]
    values = np.column_stack([times, risks, *extra.values()])
    types = ("DEBRIS",) * len(times)
    return P.EventHistory(event_id, "development", horizon, tuple(columns), values, types)


def train_test(population):
    folds = P.id_block_folds(population.event_ids)
    train_ids = np.setdiff1d(population.event_ids, folds[0])
    train = P.make_partition(population, train_ids, 0)
    test = [population.histories[i] for i in population.positions(folds[0])]
    return train, test


@pytest.mark.parametrize("family", FAMILIES)
def test_nothing_after_the_horizon_reaches_a_prediction(frame, small_config, family):
    changed = frame.copy()
    later = changed["time_to_tca"] < 2.0
    for name in changed.columns.drop(["event_id", "time_to_tca", "c_object_type", "risk"]):
        changed.loc[later, name] = 1e6
    outputs = []
    for data in (frame, changed):
        train, test = train_test(r4_data.population_from_frame(data))
        forecast = H.HistoryCandidate(family, small_config).fit(train, 42).predict(test)
        outputs.append((forecast.raw, forecast.ranking_score))
    assert np.array_equal(outputs[0][0], outputs[1][0])
    assert np.array_equal(outputs[0][1], outputs[1][1])


@pytest.mark.parametrize("family", FAMILIES)
def test_predictions_do_not_depend_on_test_labels_and_are_deterministic(
    population, small_config, family
):
    folds = P.id_block_folds(population.event_ids)
    labels = population.labels
    altered = labels.final_risk.copy()
    altered[population.positions(folds[0])] = -2.0
    other = P.Population(
        population.histories,
        P.DevelopmentLabels(labels.event_id, altered, labels.target_time_to_tca),
    )
    outputs = []
    for data in (population, other):
        train, test = train_test(data)
        outputs.append(H.HistoryCandidate(family, small_config).fit(train, 42).predict(test))
    assert np.array_equal(outputs[0].raw, outputs[1].raw)
    assert np.array_equal(outputs[0].ranking_score, outputs[1].ranking_score)


def test_outer_cv_gives_one_valid_record_per_event(population, small_config):
    fitted = []
    records = P.run_outer_cv(
        H.HistoryCandidate("ordered_history", small_config), population, fitted_out=fitted
    )
    assert sorted(r.event_id for r in records) == population.event_ids.tolist()
    assert all(r.challenge_forecast == -6.001 or r.challenge_forecast >= -6 for r in records)
    assert all(0 <= r.ranking_score <= 1 for r in records)
    assert len(fitted) == 5
    # The restricted variants use their own learner family.
    assert fitted[0].forecasts["logistic"]["learner"].startswith("logistic")
    assert fitted[0].forecasts["hgb"]["learner"].startswith("hgb")


def test_feature_sets_are_nested(population):
    histories = population.histories[:40]
    names = ("latest_risk_model", "snapshot_model", "unordered_history", "ordered_history")
    tables = [H.feature_matrix(histories, name) for name in names]
    for narrow, wide in zip(tables[:-1], tables[1:], strict=True):
        assert narrow.shape[1] < wide.shape[1]
        assert np.array_equal(narrow, wide[:, : narrow.shape[1]], equal_nan=True)


def test_shuffle_keeps_times_and_latest_message_and_unordered_features(population):
    moved = 0
    for original in population.histories:
        shuffled = H.shuffle_earlier(original, 11)
        assert np.array_equal(shuffled.time_to_tca, original.time_to_tca)
        assert np.array_equal(shuffled.values[-1], original.values[-1])
        assert np.array_equal(np.sort(shuffled.risk), np.sort(original.risk))
        for row in (H.snapshot_row, H.unordered_row, H.cadence_row):
            assert np.array_equal(row(shuffled), row(original), equal_nan=True)
        again = H.shuffle_earlier(original, 11)
        assert np.array_equal(shuffled.values, again.values)
        moved += not np.array_equal(shuffled.values, original.values)
    assert moved > 50


def test_shuffle_changes_the_ordered_features():
    original = history([6.0, 5.0, 4.0, 3.0, 2.5, 2.1], [-12.0, -11.0, -10.0, -9.0, -8.0, -7.0])
    for seed in range(20):
        shuffled = H.shuffle_earlier(original, seed)
        if not np.array_equal(shuffled.values, original.values):
            break
    assert not np.array_equal(H.trajectory_row(shuffled), H.trajectory_row(original), True)
    assert H.unordered_row(shuffled) == pytest.approx(H.unordered_row(original), nan_ok=True)


@pytest.mark.parametrize(
    "times, risks",
    [
        ([3.0], [-30.0]),
        ([3.0, 2.9999999], [-30.0, -5.0]),  # nearly tied
        ([6.9, 6.8, 2.0], [-6.0, -6.0, -6.0]),  # irregular gaps, always high
    ],
)
def test_short_nearly_tied_and_irregular_histories(times, risks):
    one = history(times, risks, miss_distance=[np.nan] * len(times))
    for family, row in H.ROWS.items():
        values = np.array(row(one), dtype=float)
        assert not np.isinf(values).any(), family
    assert len(H.ordered_row(one)) == len(
        H.ordered_row(history([5.0, 4.0], [-8.0, -7.0], a=[1, 2]))
    )
    matrix = H.feature_matrix([one, one], "ordered_history")
    assert np.isfinite(H.Preprocessor(matrix)(matrix)).all()


def test_exactly_tied_timestamps_are_rejected_by_the_contract():
    with pytest.raises(ValueError):
        history([3.0, 3.0], [-8.0, -7.0])


def test_trajectory_slope_uses_time_not_message_number():
    even = H.trajectory_row(history([5.0, 4.0, 3.0], [-9.0, -8.0, -7.0]))
    late = H.trajectory_row(history([5.0, 3.2, 3.0], [-9.0, -8.0, -7.0]))
    assert even[3] == pytest.approx(1.0)  # risk slope per day
    assert late[3] != pytest.approx(even[3])
    assert late[1] == pytest.approx(5.0)  # last change per day


def test_call_rule_and_threshold():
    probability = np.array([0.9, 0.1, 0.5, 0.01])
    assert H.call_threshold(probability, 0.5) == 0.5
    assert H.call_threshold(probability, 0.0001) == 0.9
    latest = np.array([-7.0, -4.0, -8.0, -30.0])
    forecast = H.call_forecast(probability, 0.5, np.full(4, -5.5), latest)
    assert forecast.tolist() == [-5.5, M.CLIP_VALUE, -5.5, -30.0]


def test_severity_never_falls_below_the_threshold():
    settings = H.load_config()["severity"]
    matrix = np.arange(12.0).reshape(6, 2)
    prep = H.Preprocessor(matrix)
    targets = np.array([-30.0, -5.0, -5.9, -30.0, -4.0, -8.0])
    latest = np.array([-30.0, -7.0, -5.0, -9.0, -3.0, -8.0])
    for name, predict in H.fit_severity(settings, prep(matrix), prep, targets).items():
        assert (predict(matrix, latest) >= -6.0).all(), name
    none = H.fit_severity(settings, prep(matrix), prep, np.full(6, -9.0))
    assert set(none) == set(settings["options"])


def test_standin_threshold_reproduces_persistence_calls_at_minus_six(population):
    latest = np.array([h.latest_risk for h in population.histories])
    y = population.labels.final_risk
    assert M.esa_loss(y, H.threshold_forecast(latest, -6.0)) == pytest.approx(M.esa_loss(y, latest))
    train, test = train_test(population)
    fitted = H.StandInThreshold().fit(train, 42)
    assert -7.5 <= fitted.threshold <= -4.5
    assert np.array_equal(fitted.predict(test).ranking_score, [h.latest_risk for h in test])
