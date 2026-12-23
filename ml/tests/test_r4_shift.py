"""Tests of the round 4 transport and prevalence scenario code, on simulated data."""

import numpy as np
import pandas as pd
import pytest
import r4_data
import r4_inference as I
import r4_shift as S


def test_predictor_table_has_no_identifier_or_label():
    histories = r4_data.synthetic_population(60, seed=1).histories
    table = S.predictor_table(histories)
    assert not set(S.EXCLUDED) & set(table.columns)
    assert len(table) == len(histories) and "risk" in table.columns


def test_predictor_table_ignores_messages_after_the_cutoff():
    frame = r4_data.synthetic_cdm_frame(40, seed=2)
    changed = frame.copy()
    changed.loc[changed["time_to_tca"] < 2.0, "risk"] = -2.0
    a = S.predictor_table(r4_data.population_from_frame(frame).histories)
    b = S.predictor_table(r4_data.population_from_frame(changed).histories)
    pd.testing.assert_frame_equal(a, b)


def test_standardized_differences_of_a_known_shift():
    rng = np.random.default_rng(0)
    source = pd.DataFrame({"a": rng.normal(0, 1, 4000), "b": rng.normal(0, 1, 4000)})
    target = pd.DataFrame({"a": rng.normal(1, 1, 4000), "b": rng.normal(0, 1, 4000)})
    target.loc[::4, "b"] = np.nan
    rows = {r["predictor"]: r for r in S.standardized_differences(source, target)}
    assert rows["a"]["smd"] == pytest.approx(1.0, abs=0.08)
    assert abs(rows["b"]["smd"]) < 0.08
    assert rows["b"]["target_missing"] == pytest.approx(0.25)


@pytest.mark.parametrize("model", S.MODELS)
def test_domain_classifier_separates_a_shift_and_not_a_copy(model):
    rng = np.random.default_rng(1)
    source = rng.normal(0, 1, (900, 3))
    same = S.cross_fitted_domain_scores(source, rng.normal(0, 1, (300, 3)), model)
    assert S.auc(same[:900], same[900:]) == pytest.approx(0.5, abs=0.08)
    moved = S.cross_fitted_domain_scores(source, rng.normal(1.5, 1, (300, 3)), model)
    assert S.auc(moved[:900], moved[900:]) > 0.9
    again = S.cross_fitted_domain_scores(source, rng.normal(0, 1, (300, 3)), model)
    assert again.shape == (1200,) and ((again > 0) & (again < 1)).all()


def test_auc_and_overlap_known_values():
    assert S.auc([0.1, 0.2], [0.8, 0.9]) == 1
    assert S.auc([0.5, 0.5], [0.5, 0.5]) == 0.5
    result = S.overlap(np.linspace(0, 0.6, 100), np.linspace(0.4, 1, 100), draws=200)
    assert result["source_share_in_common_range"] < 0.4
    assert result["auc_ci"][0] <= result["auc"] <= result["auc_ci"][1]
    assert sum(result["target_histogram"]) == 100


def test_importance_weights_recover_a_target_mean():
    rng = np.random.default_rng(2)
    source, target = rng.normal(0, 1, 20000), rng.normal(0.5, 1, 5000)
    # The true probability of the target domain given x.
    ratio = np.exp(0.5 * source - 0.125) * target.size / source.size
    w = S.importance_weights(ratio / (1 + ratio), source.size, target.size, cap=None)
    assert w.mean() == pytest.approx(1)
    assert np.average(source, weights=w) == pytest.approx(0.5, abs=0.04)
    capped = S.importance_weights(ratio / (1 + ratio), source.size, target.size, cap=2.0)
    assert S.effective_size(capped) >= S.effective_size(w)
    assert S.effective_size(np.ones(7)) == 7


def scenario_data(seed=3):
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(1000) < 0.03, rng.uniform(-6, -4, 1000), rng.uniform(-30, -7, 1000))
    fold = np.arange(1000) % 4
    forecast = y + rng.normal(0, 1.0, 1000)
    return y, fold, forecast


def test_prevalence_weights_keep_within_class_behaviour():
    y, fold, forecast = scenario_data()
    high = y >= -6
    w = S.prevalence_weights(y, 0.2)
    assert w[high].sum() / w.sum() == pytest.approx(0.2) and w.sum() == pytest.approx(y.size)
    assert np.unique(w[high]).size == 1 and np.unique(w[~high]).size == 1
    pieces = I.event_pieces(y, forecast)
    base, moved = S.scenario_loss(y, pieces, high.mean()), S.scenario_loss(y, pieces, 0.2)
    assert base["esa_loss"] == pytest.approx(I.pieces_loss(pieces.sum(0)))
    assert moved["recall"] == pytest.approx(base["recall"])
    assert moved["mse_high"] == pytest.approx(base["mse_high"])
    assert moved["precision"] > base["precision"]


def test_review_recall_falls_when_positives_exceed_the_budget():
    y, fold, forecast = scenario_data()
    rare = S.scenario_review(y, forecast, fold, 0.01)
    common = S.scenario_review(y, forecast, fold, 0.3)
    assert common["recall"] < rare["recall"]
    assert common["recall"] <= 0.05 / 0.3 + 0.02
    assert common["precision"] > rare["precision"]


def test_weighted_contrast_is_zero_for_identical_procedures():
    y, fold, forecast = scenario_data()
    pieces = I.event_pieces(y, forecast)
    w = np.random.default_rng(4).uniform(0.5, 2, y.size)
    assert S.weighted_contrast(y, fold, pieces, pieces, "esa_loss", w, draws=300)["p_value"] == 1
    found = S.weighted_contrast(y, fold, forecast, forecast, "high_risk_found", w, draws=300)
    assert found["estimate"] == 0 and found["ci"] == [0, 0]


def test_unit_weights_give_the_unweighted_contrast():
    y, fold, forecast = scenario_data()
    other = y + np.random.default_rng(5).normal(0, 1.0, y.size)
    ones = np.ones(y.size)
    a, b = I.event_pieces(y, forecast), I.event_pieces(y, other)
    assert S.weighted_estimate(y, fold, a, b, "esa_loss", ones) == pytest.approx(I.loss_delta(a, b))
    positive = (y >= -6).astype(float)
    count = I.found_delta(forecast, other, positive, fold)
    recall = S.weighted_estimate(y, fold, forecast, other, "high_risk_found", ones)
    assert recall == pytest.approx(count / positive.sum())


def test_outcome_and_latest_shares():
    latest = np.array([-5.0, -5.0, -20.0, -20.0, -20.0])
    final = np.array([-5.0, -20.0, -5.0, -20.0, -20.0])
    out = S.outcome_and_latest(latest, final)
    assert out["ended_high"]["count"] == 2 and out["ended_high"]["of"] == 5
    assert out["ended_high_given_latest_high"]["share"] == 0.5
    assert out["latest_high_given_ended_low"]["share"] == pytest.approx(1 / 3)
    low, high = out["ended_high"]["ci95"]
    assert low < 0.4 < high
    assert S.binomial_share(0, 4)["ci95"][0] == 0
