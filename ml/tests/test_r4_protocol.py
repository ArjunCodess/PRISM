import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import r4_data
import r4_metrics as M
import r4_protocol as P


@pytest.fixture(scope="module")
def population():
    return r4_data.synthetic_population(600, seed=1)


class Cascade:
    """A toy tuned procedure: move the call threshold on latest risk, chosen on inner folds."""

    procedure = "toy_cascade"
    thresholds = (-7.0, -6.5, -6.0, -5.5, -5.0)

    def fit(self, train, seed):
        latest = np.array([h.latest_risk for h in train.histories])

        def loss(threshold, rows):
            value = M.esa_loss(train.targets[rows], self.apply(latest[rows], threshold))
            return np.inf if np.isnan(value) else value

        def inner_loss(threshold):
            return sum(loss(threshold, valid) for _, valid in train.inner_splits())

        level = float(train.targets[train.labels.high].mean())
        return Fitted(min(self.thresholds, key=inner_loss), level)

    @staticmethod
    def apply(latest, threshold, level=-5.0):
        return np.where(latest >= threshold, level, -30.0)


class Fitted:
    def __init__(self, threshold, level):
        self.threshold, self.level = threshold, level
        self.selected_config_id = f"t={threshold}"

    def predict(self, histories):
        latest = np.array([h.latest_risk for h in histories])
        return P.Forecast(Cascade.apply(latest, self.threshold, self.level), latest)


def _relabel(population, event_ids, values):
    final = np.array(population.labels.final_risk)
    final[population.positions(event_ids)] = values
    labels = P.DevelopmentLabels(population.event_ids, final, population.labels.target_time_to_tca)
    return P.Population(population.histories, labels)


def test_protocol_freezes_hypotheses_and_states_retrospective_status():
    protocol = P.load_protocol()
    assert [h["id"] for h in protocol["hypotheses"]] == ["H1", "H2", "H3"]
    family = ["H1", "H2", "H3"]
    assert protocol["multiplicity"] == {"method": "holm", "family": family, "alpha": 0.05}
    assert protocol["status"] == "retrospective"
    assert "Nothing in round 4 is prospective" in protocol["retrospective_statement"]
    assert protocol["practical_effects"]["esa_loss_absolute"] == 0.03
    assert protocol["practical_effects"]["high_risk_events_found"] == 3
    assert protocol["bootstrap"]["draws"] == M.BOOTSTRAP_DRAWS == 10_000
    assert protocol["seeds"]["bootstrap"] == M.BOOTSTRAP_SEED
    assert protocol["review"]["budget"] == M.REVIEW_BUDGET
    assert protocol["high_risk_threshold"] == M.HIGH_RISK_THRESHOLD
    assert protocol["challenge_clip_value"] == M.CLIP_VALUE
    assert protocol["horizon_days"] == P.PRIMARY_HORIZON_DAYS
    assert protocol["inner_folds"]["count"] == 4
    assert protocol["populations"]["development"]["events"] == 8293
    assert protocol["populations"]["development"]["high_risk"] == 66


def test_recorded_splits_cover_8293_events_disjointly():
    splits = json.loads(P.SPLITS_PATH.read_text(encoding="utf-8"))
    assert splits["protocol_sha256"] == P.content_digest(P.load_protocol())
    assert splits["events"] == 8293
    outer = splits["outer_folds"]
    tests = [np.array(fold["test_ids"]) for fold in outer]
    assert len(tests) == 5
    joined = np.concatenate(tests)
    assert joined.size == np.unique(joined).size == 8293
    assert P.ids_digest(joined) == splits["event_ids_sha256"]
    assert sum(fold["test_high_risk"] for fold in outer) == 66
    for fold, test in zip(outer, tests, strict=True):
        assert np.array_equal(P.id_block_folds(joined)[fold["fold"]], test)
        assert P.ids_digest(test) == fold["test_ids_sha256"]
        assert fold["train_events"] == 8293 - test.size
        assert len(fold["inner_fold_by_sorted_train_id"]) == fold["train_events"]
        counts = Counter(fold["inner_fold_by_sorted_train_id"])
        assert [counts[str(i)] for i in range(4)] == fold["inner_events"]
        assert np.ptp(fold["inner_events"]) <= 1 and np.ptp(fold["inner_high_risk"]) <= 1
        assert sum(fold["inner_high_risk"]) == 66 - fold["test_high_risk"]
    assert len(splits["repeated_partitions"]) == 20
    text = P.SPLITS_PATH.read_text(encoding="utf-8")
    assert "final_risk" not in text and '"y"' not in text


def test_stratified_folds_balance_and_ignore_input_order():
    ids = np.arange(100, 351)
    high = ids % 23 == 0
    folds = P.stratified_folds(ids, high, 4, "k")
    assert np.ptp(np.bincount(folds)) <= 1
    assert np.ptp(np.bincount(folds[high], minlength=4)) <= 1
    order = np.random.default_rng(0).permutation(ids.size)
    assert np.array_equal(P.stratified_folds(ids[order], high[order], 4, "k"), folds[order])
    assert not np.array_equal(P.stratified_folds(ids, high, 4, "other"), folds)


def test_repeated_partitions_are_seeded(population):
    ids, high = population.event_ids, population.labels.high
    first = P.repeated_folds(ids, high, 0)
    again = P.repeated_folds(ids, high, 0)
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(first[0], P.repeated_folds(ids, high, 1)[0])
    P.check_folds(ids, first)
    with pytest.raises(ValueError, match="two outer"):
        P.check_folds(ids, [ids, ids[:1]])
    with pytest.raises(ValueError, match="cover"):
        P.check_folds(ids, [ids[1:]])


def test_partition_holds_only_training_events(population):
    folds = P.id_block_folds(population.event_ids)
    train_ids = np.setdiff1d(population.event_ids, folds[2])
    train = P.make_partition(population, train_ids, 2)
    assert np.array_equal(train.event_ids, train_ids)
    assert not set(train.event_ids) & set(folds[2])
    seen = []
    for fit, valid in train.inner_splits():
        assert not set(fit) & set(valid) and fit.size + valid.size == len(train)
        seen.extend(valid)
    assert sorted(seen) == list(range(len(train)))
    part = train.subset(next(train.inner_splits())[0])
    assert len(part) == part.inner_fold.size < len(train)


def test_permuting_held_out_labels_changes_nothing_in_that_fold(population):
    folds = P.id_block_folds(population.event_ids)
    fitted: list = []
    records = P.run_outer_cv(Cascade(), population, fitted_out=fitted)
    rng = np.random.default_rng(0)
    for f, test in enumerate(folds):
        held = population.labels.final_risk[population.positions(test)]
        altered = _relabel(population, test, rng.permutation(held))
        assert not np.array_equal(altered.labels.final_risk, population.labels.final_risk)
        again: list = []
        other = P.run_outer_cv(Cascade(), altered, fitted_out=again)
        assert (again[f].threshold, again[f].level) == (fitted[f].threshold, fitted[f].level)
        assert [r for r in other if r.outer_fold == f] == [r for r in records if r.outer_fold == f]
        train_ids = np.setdiff1d(population.event_ids, test)
        a = P.make_partition(population, train_ids, f)
        b = P.make_partition(altered, train_ids, f)
        assert np.array_equal(a.inner_fold, b.inner_fold)
        assert np.array_equal(a.targets, b.targets)


def test_training_labels_do_reach_the_fit(population):
    """Positive control for the test above."""
    fitted: list = []
    P.run_outer_cv(Cascade(), population, fitted_out=fitted)
    high = population.event_ids[population.labels.high]
    altered = _relabel(population, high, -3.0)
    again: list = []
    P.run_outer_cv(Cascade(), altered, fitted_out=again)
    assert [f.level for f in again] != [f.level for f in fitted]


def test_one_outer_prediction_per_event(population):
    records = P.run_outer_cv(P.Persistence(), population)
    assert sorted(r.event_id for r in records) == population.event_ids.tolist()
    assert {r.outer_fold for r in records} == set(range(5))
    assert all(r.raw_forecast == r.ranking_score for r in records)
    assert all(r.challenge_forecast == M.clip_challenge(r.raw_forecast) for r in records)
    frame = P.records_frame(records)
    assert P.records_from_frame(frame) == records
    summary = M.score_records(records, population.labels)["persistence"]
    latest = [h.latest_risk for h in population.histories]
    assert summary["esa_loss"] == M.esa_loss(population.labels.final_risk, latest)


def test_alternative_partition_needs_its_folds(population):
    with pytest.raises(ValueError, match="needs its folds"):
        P.run_outer_cv(P.Persistence(), population, partition="repeat00")
    folds = P.repeated_folds(population.event_ids, population.labels.high, 0)
    records = P.run_outer_cv(P.Persistence(), population, folds, "repeat00")
    assert {r.partition for r in records} == {"repeat00"}


def test_records_reject_bad_forecasts(population):
    histories = population.histories[:2]
    for forecast in (
        P.Forecast(np.array([1.0])),
        P.Forecast(np.array([np.nan, -7.0])),
        P.Forecast(np.array([-7.0, -7.0]), challenge=np.array([-7.0, -6.001])),
    ):
        with pytest.raises(ValueError):
            P.make_records(histories, forecast, 0, "p", "c")


def test_official_labels_cannot_enter_a_training_population(population):
    labels = population.labels
    official = P.EvaluationLabels(labels.event_id, labels.final_risk, labels.target_time_to_tca)
    with pytest.raises(P.OfficialLabelError):
        P.Population(population.histories, official)
    inner = np.zeros(len(population), int)
    with pytest.raises(P.OfficialLabelError):
        P.TrainingPartition(population.histories, official, inner, 0, "id_blocks")
    frame = r4_data.synthetic_cdm_frame(40, seed=2)
    official_histories = r4_data.official_histories_from_frame(frame)
    disguised = P.DevelopmentLabels(
        [h.event_id for h in official_histories], np.zeros(40), np.zeros(40)
    )
    with pytest.raises(P.OfficialLabelError):
        P.TrainingPartition(official_histories, disguised, np.zeros(40), 0, "id_blocks")


def _fake_private_labels(raw_dir):
    return pd.DataFrame({"event_id": [1, 0], "y": [-5.0, -30.0], "target_time_to_tca": [0.1, 0.2]})


def test_official_label_loading_is_guarded(monkeypatch):
    monkeypatch.setattr(r4_data, "load_official_test_labels", _fake_private_labels)
    with pytest.raises(TypeError):
        r4_data.load_official_labels()
    with pytest.raises(P.OfficialLabelError, match="evaluation only"):
        r4_data.load_official_labels(purpose="selection")
    with P.official_labels_forbidden():
        with pytest.raises(P.OfficialLabelError, match="fit or selection"):
            r4_data.load_official_labels(purpose="evaluation")
    labels = r4_data.load_official_labels(purpose="evaluation")
    assert labels.event_id.tolist() == [0, 1] and labels.population == "official"


def test_a_candidate_cannot_read_official_labels_while_fitting(monkeypatch, population):
    monkeypatch.setattr(r4_data, "load_official_test_labels", _fake_private_labels)

    class Peeking(P.Persistence):
        def fit(self, train, seed):
            r4_data.load_official_labels(purpose="evaluation")
            return self

    with pytest.raises(P.OfficialLabelError):
        P.run_outer_cv(Peeking(), population)
    official = r4_data.official_histories_from_frame(r4_data.synthetic_cdm_frame(20, seed=3))
    with pytest.raises(P.OfficialLabelError):
        P.run_official(Peeking(), population, official)


def test_run_official_uses_official_histories_only(population):
    official = r4_data.official_histories_from_frame(r4_data.synthetic_cdm_frame(20, seed=3))
    records = P.run_official(P.Persistence(), population, official)
    assert len(records) == 20
    assert {(r.outer_fold, r.population, r.partition) for r in records} == {
        (-1, "official", "official")
    }
    with pytest.raises(ValueError, match="official histories only"):
        P.run_official(P.Persistence(), population, population.histories)


def test_split_manifest_is_byte_stable(population):
    first = P.render_manifest(P.split_manifest(population, {"a": "b"}))
    second = P.render_manifest(P.split_manifest(population, {"a": "b"}))
    assert first == second and b"\r" not in first
    assert json.loads(first)["events"] == len(population)
