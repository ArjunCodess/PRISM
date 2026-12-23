"""Discrete-time hazard of a first reported crossing (round 4, WP4). Invented data only."""

import numpy as np
import pytest
import r4_data
import r4_hazard as H
import r4_landmarks as L
import r4_protocol as P
from sklearn.metrics import roc_auc_score


@pytest.fixture(scope="module")
def config():
    result = L.load_config()
    result["bootstrap"] = {"draws": 200, "seed": 42}
    return result


def test_bins_are_half_open_and_the_last_one_takes_reports_after_tca():
    times = np.array([1.99, 1.5, 1.49, 1.0, 0.5, 0.49, 0.0, -0.1])
    np.testing.assert_array_equal(H.bin_of(times, 2.0, 0.5), [0, 0, 1, 1, 2, 3, 3, 3])
    with pytest.raises(ValueError, match="whole number"):
        H.bin_count(2.0, 0.3)


def test_first_reported_crossing_is_not_the_final_status():
    times = np.array([2.5, 2.2, 1.8, 1.1, 0.9, 0.2])
    risk = np.array([-8.0, -7.0, -7.0, -5.5, -5.0, -7.5])
    result = H.outcome(times, risk, 2.0, 0.5)
    assert result.crossed and result.crossing_bin == 1
    assert result.crossing_time == 1.1 and result.gap_days == pytest.approx(0.7)
    np.testing.assert_array_equal(result.observed, [True, True, True, True])
    assert risk[-1] < -6  # crossed, then fell back


def test_a_bin_without_a_report_is_unobserved():
    result = H.outcome(np.array([2.1, 0.3]), np.array([-9.0, -9.0]), 2.0, 0.5)
    assert not result.crossed and np.isnan(result.gap_days)
    np.testing.assert_array_equal(result.observed, [False, False, False, True])


def test_incidence_multiplies_observation_and_crossing():
    p_report = np.array([[0.5, 1.0]])
    p_crossing = np.array([[0.4, 0.5]])
    np.testing.assert_allclose(H.incidence(p_report, p_crossing), [[0.2, 0.8 * 0.5]])
    rng = np.random.default_rng(0)
    values = H.incidence(rng.random((50, 8)), rng.random((50, 8)))
    assert (values >= 0).all() and (values.sum(axis=1) <= 1 + 1e-12).all()


def test_weighted_auc_matches_scikit_learn_with_ties_and_weights():
    rng = np.random.default_rng(2)
    score = np.round(rng.random(200), 1)
    positive = rng.random(200) < 0.2
    weights = rng.integers(0, 4, 200).astype(float)
    got = H.weighted_auc(score, positive, weights)[0]
    assert got == pytest.approx(roc_auc_score(positive, score, sample_weight=weights))


def event_frame(n_events=600, seed=0, high_share=0.3):
    """Reports every third of a day; some events rise above -6 late, and some fall back."""
    rng = np.random.default_rng(seed)
    base = r4_data.synthetic_cdm_frame(n_events, seed)
    template = base.groupby("event_id").first().reset_index()
    rows = []
    for record in template.to_dict("records"):
        level = rng.uniform(-9.0, -6.05)
        rises = rng.random() < high_share
        for time in np.arange(6.0, 0.0, -0.33):
            risk = level + rng.normal(0, 0.05)
            if rises and time < 2.0:
                risk = -5.5 if (time > 0.5 or level > -7.5) else -7.0
            rows.append(record | {"time_to_tca": float(time), "risk": float(min(risk, -5.0))})
    import pandas as pd

    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def prepared(config):
    frame = event_frame()
    population = r4_data.population_from_frame(frame, 2.0)
    folds = P.id_block_folds(population.event_ids)
    by_event = H.streams(frame)
    return population, folds, by_event, H.risk_set(population, by_event, 0.5)


def test_risk_set_holds_only_events_below_threshold(prepared):
    population, _, _, data = prepared
    assert all(h.latest_risk < -6 for h in data.histories)
    counts = H.crossing_counts(data)
    below = sum(h.latest_risk < -6 for h in population.histories)
    assert counts["below_threshold_at_landmark"] == below == len(data)
    assert counts["later_reported_crossing"] == (
        counts["crossed_and_final_high"] + counts["crossed_then_final_below"]
    )
    assert counts["crossed_then_final_below"] > 0
    assert counts["final_high_without_reported_crossing"] == 0


def test_test_outcomes_never_reach_their_own_predictions(prepared, config):
    _, folds, _, data = prepared
    first = H.cross_validate(data, folds, config)
    blank = H.Outcome(np.zeros(4, bool), -1, float("nan"), float("nan"))
    changed = tuple(
        blank if h.event_id in set(folds[0].tolist()) else o
        for h, o in zip(data.histories, data.outcomes, strict=True)
    )
    altered = H.RiskSet(2.0, 0.5, data.histories, changed, data.final_high)
    second = H.cross_validate(altered, folds, config)
    held = first["fold"] == 0
    np.testing.assert_array_equal(first["probability"][held], second["probability"][held])
    assert not np.array_equal(first["probability"][~held], second["probability"][~held])


def test_at_risk_bins_end_with_the_first_crossing():
    none = H.Outcome(np.ones(4, bool), -1, float("nan"), float("nan"))
    second = H.Outcome(np.ones(4, bool), 1, 1.0, 0.3)
    np.testing.assert_array_equal(H.at_risk_bins([none, second], 4), [[1, 1, 1, 1], [1, 1, 0, 0]])


def test_evaluation_accounts_for_every_crossing(prepared, config):
    population, folds, by_event, data = prepared
    result, arrays = H.analyse(population, by_event, folds, config)
    assert result["feasibility"]["feasible"], result["feasibility"]["reasons"]
    bins = result["evaluation"]["bins"]
    assert sum(b["first_crossings"] for b in bins) == data.crossed.sum()
    assert bins[0]["events_not_yet_crossed"] == len(data)
    assert all(b["with_a_report"] <= b["events_not_yet_crossed"] for b in bins)
    assert arrays["probability"].shape == (len(data),)
    report = result["evaluation"]["report_in_bin"]
    assert report["rows"] == sum(b["events_not_yet_crossed"] for b in bins)
    assert 0 <= report["brier_model"] <= 1 and 0 <= report["brier_bin_rate"] <= 1
    assert ((arrays["probability"] >= 0) & (arrays["probability"] <= 1)).all()


def test_too_few_crossings_is_reported_as_infeasible_without_a_fit(config, monkeypatch):
    frame = event_frame(150, 1, high_share=0.05)
    population = r4_data.population_from_frame(frame, 2.0)
    folds = P.id_block_folds(population.event_ids)
    monkeypatch.setattr(H.HazardModel, "fit", lambda *a: pytest.fail("fitted"))
    result, arrays = H.analyse(population, H.streams(frame), folds, config)
    assert arrays is None and "evaluation" not in result
    assert not result["feasibility"]["feasible"]
    assert "per parameter" in result["feasibility"]["reasons"][0]


def test_long_gaps_before_crossings_are_reported_as_infeasible(prepared, config):
    _, folds, _, data = prepared
    far = tuple(
        H.Outcome(o.observed, o.crossing_bin, o.crossing_time, 2.0) if o.crossed else o
        for o in data.outcomes
    )
    altered = H.RiskSet(2.0, 0.5, data.histories, far, data.final_high)
    report = H.feasibility(altered, folds, config)
    assert not report["feasible"] and "within one bin" in report["reasons"][-1]
