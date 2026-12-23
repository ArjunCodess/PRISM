import math
import sys
from pathlib import Path

import numpy as np
import pytest

# scripts/rt3_analyses.py is a wrapper with the module's name: put the module first.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml/src"))
import r4_metrics as M
from evaluate import clip_for_esa, esa_loss
from r4_protocol import DevelopmentLabels, EvaluationLabels, PredictionRecord
from rt3_analyses import loss_from_sums as rt3_loss_from_sums
from rt3_analyses import loss_pieces as rt3_loss_pieces

AT = -6.0
ABOVE = np.nextafter(-6.0, 0.0)
BELOW = np.nextafter(-6.0, -np.inf)


def test_clip_at_above_below_and_atom():
    clipped = M.clip_challenge([AT, ABOVE, BELOW, -30.0])
    assert clipped.tolist() == [AT, ABOVE, -6.001, -6.001]
    assert np.array_equal(M.clip_challenge(clipped), clipped)


def test_calls_at_the_boundary():
    y = np.full(4, -5.0)
    pieces = M.loss_pieces(y, [AT, ABOVE, BELOW, -30.0])
    assert pieces[:, 0].tolist() == [1, 1, 0, 0]  # true positives
    assert pieces[:, 2].tolist() == [0, 0, 1, 1]  # misses
    assert pieces[2, 3] == pytest.approx((-5.0 + 6.001) ** 2)
    assert pieces[3, 3] == pieces[2, 3]
    # A true value exactly at -6 is high; just below it is not.
    assert M.is_high([AT, ABOVE, BELOW, -30.0]).tolist() == [True, True, False, False]


def test_loss_by_hand():
    y = np.array([-5.0, -6.0, -8.0, -30.0])
    forecast = np.array([-5.5, -7.0, -5.0, -30.0])
    # tp 1, fn 1, fp 1; squared errors 0.25 and (-6 + 6.001)^2.
    mse = (0.25 + 0.001**2) / 2
    assert M.esa_loss(y, forecast) == pytest.approx(mse / (5 / (5 + 4 + 1)))


def test_no_positives_is_undefined_and_no_true_positive_is_infinite():
    assert math.isnan(M.esa_loss([-30.0, -8.0], [-5.0, -30.0]))
    assert M.esa_loss([-5.0, -30.0], [-30.0, -30.0]) == math.inf
    assert M.esa_loss([-5.0, -30.0], [-30.0, -5.0]) == math.inf


def test_matches_round3_and_legacy_scoring():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(500) < 0.1, rng.uniform(-6, -3, 500), rng.uniform(-30, -6.1, 500))
    forecast = y + rng.normal(0, 1, 500)
    reference = rt3_loss_from_sums(rt3_loss_pieces(y, forecast).sum(0))
    assert M.esa_loss(y, forecast) == float(reference)
    assert M.esa_loss(y, forecast) == pytest.approx(esa_loss(y, clip_for_esa(forecast))["esa_loss"])
    assert np.array_equal(M.loss_pieces(y, forecast), rt3_loss_pieces(y, forecast))


def test_pooled_loss_is_not_the_mean_of_fold_losses():
    y = np.array([-5.0, -30.0, -5.0, -5.0, -5.0, -30.0])
    forecast = np.array([-5.1, -30.0, -5.0, -30.0, -5.0, -5.0])
    fold = np.array([0, 0, 1, 1, 1, 1])
    summary = M.pooled_summary(y, forecast, fold)
    assert summary["esa_loss"] == M.esa_loss(y, forecast)
    folds = list(summary["fold_losses"].values())
    assert summary["mean_fold_loss"] == pytest.approx(np.mean(folds))
    assert summary["mean_fold_loss"] != pytest.approx(summary["esa_loss"])
    assert (summary["tp"], summary["fp"], summary["fn"], summary["positives"]) == (3, 1, 1, 4)


def test_review_count_uses_exact_arithmetic():
    assert M.review_count(1660) == 83
    assert M.review_count(1656) == 83
    assert M.review_count(1661) == 84


def test_review_ties_count_in_expectation_and_ignore_order():
    y = np.array([-5.0, -30.0, -5.0, -30.0] + [-30.0] * 36)
    score = np.r_[[-3.0], [-10.0] * 3, [-30.0] * 36]
    fold = np.zeros(40, int)
    # Budget 2 of 40: the best event, then one of three tied events of which one is high.
    result = M.review_found(y, score, fold)
    assert result["reviewed"] == 2
    assert result["found"] == pytest.approx(1 + 1 / 3)
    order = np.random.default_rng(1).permutation(40)
    assert M.review_found(y[order], score[order], fold)["found"] == pytest.approx(result["found"])


def test_weighted_review_equals_review_of_the_resampled_events():
    rng = np.random.default_rng(3)
    y = np.where(rng.random(90) < 0.2, -5.0, -30.0)
    score = rng.integers(0, 8, 90).astype(float)
    fold = np.repeat([0, 1, 2], 30)
    weights = next(M.event_weights(M.bootstrap_strata(y, fold), draws=20, seed=5))
    found = M._found(score, M.is_high(y).astype(float), fold, weights, 0.1)
    for row, total in zip(weights.astype(int), found.sum(axis=1), strict=True):
        index = np.repeat(np.arange(90), row)
        expected = M.review_found(y[index], score[index], fold[index], 0.1)["found"]
        assert total == pytest.approx(expected)


def test_bootstrap_strata_keep_block_outcome_counts():
    y = np.array([-5.0, -30.0, -30.0, -5.0, -5.0, -30.0, -30.0])
    fold = np.array([0, 0, 0, 1, 1, 1, 1])
    strata = M.bootstrap_strata(y, fold)
    assert len(np.unique(strata)) == 4
    weights = np.concatenate(list(M.event_weights(strata, draws=1200, seed=42)))
    assert weights.shape == (1200, 7)
    for value in np.unique(strata):
        assert (weights[:, strata == value].sum(axis=1) == (strata == value).sum()).all()
    again = np.concatenate(list(M.event_weights(strata, draws=1200, seed=42)))
    assert np.array_equal(weights, again)


def test_paired_comparisons_report_odd_draws_separately():
    y = np.r_[-5.0, np.full(30, -30.0)]
    fold = np.zeros(31, int)
    good, never = y.copy(), np.full(31, -30.0)
    result = M.compare_loss(y, good, never, fold, draws=400)
    assert result["estimate"] == -math.inf
    assert result["stratified"]["negative_infinite_draws"] == 400
    assert result["stratified"]["undefined_draws"] == 0
    assert result["stratified"]["comparator_infinite_draws"] == 400
    # Without stratification some draws hold no positive at all.
    assert result["unstratified"]["undefined_draws"] > 0
    assert result["unstratified"]["positive_infinite_draws"] == 0
    total = (
        result["unstratified"]["negative_infinite_draws"]
        + result["unstratified"]["undefined_draws"]
    )
    assert total == 400
    same = M.compare_loss(y, good, good, fold, draws=200)
    assert same["estimate"] == 0 and same["stratified"]["p_value"] == 1.0
    assert M.json_safe(result)["estimate"] == "-inf"


def test_summarize_draws():
    result = M.summarize_draws(1.0, [1.0, 2.0, math.inf, math.nan, -math.inf])
    assert result["undefined_draws"] == 1
    assert result["positive_infinite_draws"] == result["negative_infinite_draws"] == 1
    assert result["finite_draws"] == 2
    assert result["ci"] == [-math.inf, math.inf]
    assert M.summarize_draws(0.0, [math.nan])["ci"] is None
    assert M.summarize_draws(1.0, np.ones(999))["p_value"] == pytest.approx(0.002)


def test_compare_found_is_zero_for_identical_rankings():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(200) < 0.1, -5.0, -30.0)
    score = y + rng.normal(0, 3, 200)
    fold = np.repeat([0, 1], 100)
    same = M.compare_found(y, score, score, fold, draws=300)
    assert same["estimate"] == 0 and same["stratified"]["ci"] == [0.0, 0.0]
    better = M.compare_found(y, y, score, fold, draws=300)
    assert better["estimate"] >= 0


def test_holm():
    result = M.holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})
    assert [result[k]["p_holm"] for k in ("H1", "H2", "H3")] == pytest.approx([0.03, 0.06, 0.06])
    assert [result[k]["reject"] for k in ("H1", "H2", "H3")] == [True, False, False]
    with pytest.raises(ValueError):
        M.holm({"H1": float("nan")})


def _records(ids, forecasts, procedure="a", population="development", fold=0):
    return [
        PredictionRecord(
            int(i),
            fold,
            procedure,
            2.0,
            float(f),
            float(M.clip_challenge(f)),
            float(f),
            "c",
            population=population,
        )
        for i, f in zip(ids, forecasts, strict=True)
    ]


def test_scorer_needs_exactly_one_prediction_per_event():
    labels = DevelopmentLabels([1, 2, 3], [-5.0, -30.0, -5.5], [0.1, 0.1, 0.1])
    records = _records([3, 1, 2], [-5.5, -5.0, -30.0])
    summary = M.score_records(records, labels)["a"]
    assert summary["esa_loss"] == 0 and summary["mae"] == 0 and summary["n"] == 3
    with pytest.raises(ValueError, match="lack a prediction"):
        M.score_records(records[:2], labels)
    with pytest.raises(ValueError, match="more than one"):
        M.score_records(records + records[:1], labels)
    with pytest.raises(ValueError, match="unknown"):
        M.score_records(records + _records([9], [-5.0]), labels)
    official = EvaluationLabels([1, 2, 3], [-5.0, -30.0, -5.5], [0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="different populations"):
        M.score_records(records, official)
    with pytest.raises(ValueError, match="same outer folds"):
        M.score_records(records + _records([1, 2, 3], [-5.0, -30.0, -5.5], "b", fold=1), labels)


def test_compare_records():
    labels = DevelopmentLabels(range(40), [-5.0] * 4 + [-30.0] * 36, [0.1] * 40)
    records = _records(range(40), labels.final_risk) + _records(
        range(40), labels.final_risk - 0.5, "b"
    )
    loss = M.compare_records(records, labels, "a", "b", draws=100)
    assert loss["estimate"] < 0 and loss["metric"] == "esa_loss"
    found = M.compare_records(records, labels, "a", "b", "high_risk_found", draws=100)
    assert found["estimate"] == 0
    with pytest.raises(ValueError, match="unknown metric"):
        M.compare_records(records, labels, "a", "b", "auc")
