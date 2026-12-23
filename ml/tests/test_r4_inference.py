"""Simulation and known-answer tests of the round 4 inference code."""

import importlib.util
import math

import numpy as np
import pytest
import r4_inference as I
import r4_metrics as M
import r4_protocol as P

spec = importlib.util.spec_from_file_location(
    "r4_inference_script", P.ROOT / "scripts/r4_inference.py"
)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def population(n=600, positives=8, seed=0, folds=3):
    """Targets with few positives and two noisy forecasts."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(-30, -7, n)
    high = rng.choice(n, positives, replace=False)
    y[high] = rng.uniform(-6, -3, positives)
    fold = np.arange(n) % folds
    a = y + rng.normal(0, 1.5, n)
    b = y + rng.normal(0, 1.5, n)
    return y, fold, a, b


# Loss arithmetic.


def test_loss_matches_the_contract_scorer_on_random_forecasts():
    for seed in range(5):
        y, fold, a, _ = population(seed=seed)
        mine = I.pieces_loss(I.event_pieces(y, a).sum(0))
        assert mine == pytest.approx(M.esa_loss(y, a), rel=1e-12)
    assert np.array_equal(I.event_pieces(y, a), M.loss_pieces(y, a))


def test_loss_is_infinite_without_a_true_positive_and_undefined_without_positives():
    y = np.array([-5.0, -20.0, -8.0])
    low = I.event_pieces(y, np.full(3, -20.0))
    assert I.pieces_loss(low.sum(0)) == np.inf
    assert math.isnan(I.pieces_loss(low[1:].sum(0)))


def test_clipped_low_forecasts_score_as_the_clip_value():
    pieces = I.event_pieces([-5.0], [-25.0])
    assert pieces[0, 3] == pytest.approx((-5.0 - -6.001) ** 2)


def test_weighted_loss_with_integer_weights_equals_repeating_events():
    y, _, a, _ = population(seed=1)
    counts = np.random.default_rng(1).integers(0, 4, y.size)
    repeated = I.event_pieces(np.repeat(y, counts), np.repeat(a, counts)).sum(0)
    assert I.pieces_loss(counts @ I.event_pieces(y, a)) == pytest.approx(I.pieces_loss(repeated))


# Review budget.


def brute_force_found(y, score, fold, orders=4000, seed=0):
    """Average over random tie-breaking orders."""
    rng = np.random.default_rng(seed)
    high = y >= -6
    total = 0
    for _ in range(orders):
        jitter = rng.random(y.size)
        for f in np.unique(fold):
            where = np.flatnonzero(fold == f)
            top = where[np.lexsort((jitter[where], -score[where]))][: math.ceil(0.05 * where.size)]
            total += high[top].sum()
    return total / orders


def test_known_ties_are_counted_in_expectation():
    # One block of 40: quota 2. One clear event, then four tied for the last place.
    score = np.r_[9.0, np.full(4, 5.0), np.zeros(35)]
    y = np.full(40, -20.0)
    y[[1, 2]] = -5.0
    chance = I.review_probability(score, np.zeros(40))
    assert chance[0] == 1 and np.allclose(chance[1:5], 0.25) and chance.sum() == pytest.approx(2)
    assert np.sum(chance * (y >= -6)) == pytest.approx(0.5)
    assert brute_force_found(y, score, np.zeros(40)) == pytest.approx(0.5, abs=0.03)
    weighted = I.weighted_found(score, (y >= -6).astype(float), np.zeros(40), np.ones((1, 40)))
    assert weighted["found"][0] == pytest.approx(0.5)


def test_weighted_found_matches_the_contract_and_is_order_free():
    y, fold, a, _ = population(seed=2)
    score = np.round(a / 4)  # many ties
    mine = I.weighted_found(score, (y >= -6).astype(float), fold, np.ones((1, y.size)))
    assert mine["found"][0] == pytest.approx(M.review_found(y, score, fold)["found"])
    assert np.sum(I.review_probability(score, fold) * (y >= -6)) == pytest.approx(mine["found"][0])
    order = np.random.default_rng(3).permutation(y.size)
    shuffled = I.weighted_found(
        score[order], (y >= -6).astype(float)[order], fold[order], np.ones((1, y.size))
    )
    assert shuffled["found"][0] == pytest.approx(mine["found"][0])


# Paired inference on known situations.


def test_identical_procedures_show_no_effect():
    y, fold, a, _ = population(seed=4)
    pieces = I.event_pieces(y, a)
    result = I.paired(y, fold, pieces, pieces, "esa_loss", draws=500)
    for stream in ("stratified", "unstratified", "independent_stream"):
        assert result[stream]["estimate"] == 0
        assert result[stream]["p_value"] == 1
    found = I.paired(y, fold, a, a, "high_risk_found", draws=500)
    assert found["estimate"] == 0 and found["stratified"]["ci"] == [0, 0]


def test_exchangeable_procedures_are_rarely_rejected():
    rejected = 0
    for seed in range(20):
        y, fold, a, b = population(positives=20, seed=100 + seed)
        result = I.paired(y, fold, I.event_pieces(y, a), I.event_pieces(y, b), "esa_loss", 400)
        rejected += result["stratified"]["p_value"] <= 0.05
    assert rejected <= 5


def test_a_real_difference_is_detected_and_the_two_streams_agree():
    y, fold, a, _ = population(positives=40, seed=5)
    worse = np.where(y >= -6, y - 1.5, a)
    result = I.paired(y, fold, I.event_pieces(y, y), I.event_pieces(y, worse), "esa_loss", 2000)
    assert result["estimate"] < 0 and result["stratified"]["p_value"] < 0.01
    low, high = result["stratified"]["ci"]
    other = result["independent_stream"]["ci"]
    width = high - low
    assert abs(other[0] - low) < 0.15 * width and abs(other[1] - high) < 0.15 * width


def test_rare_positives_give_counted_infinite_and_undefined_draws():
    y = np.full(60, -20.0)
    y[0] = -5.0
    good, bad = y.copy(), y.copy()
    bad[0] = -10.0
    fold = np.zeros(60)
    a, b = I.event_pieces(y, good), I.event_pieces(y, bad)
    result = I.paired(y, fold, a, b, "esa_loss", 500)
    assert result["estimate"] == -np.inf
    assert result["stratified"]["negative_infinite_draws"] == 500
    loose = result["unstratified"]
    assert loose["undefined_draws"] > 0  # draws without the only positive
    assert loose["undefined_draws"] + loose["negative_infinite_draws"] == 500
    assert M.holm({"x": result["stratified"]["p_value"]})["x"]["reject"]


def test_resample_counts_keep_stratum_totals():
    strata = np.array([0] * 7 + [1] * 3 + [2] * 5)
    counts = np.vstack(list(I.resample_counts(strata, 700, seed=1, chunk=300)))
    assert counts.shape == (700, 15)
    for value, size in ((0, 7), (1, 3), (2, 5)):
        assert (counts[:, strata == value].sum(axis=1) == size).all()
    assert counts.mean(axis=0) == pytest.approx(np.ones(15), abs=0.12)


# Influence.


def planted_pair():
    """Challenger beats comparator only through one positive it alone calls."""
    y = np.array([-5.0, -5.0, -5.0, -20.0, -20.0, -20.0])
    challenger = np.array([-5.0, -5.0, -5.0, -20.0, -20.0, -20.0])
    comparator = np.array([-5.0, -5.0, -9.0, -20.0, -20.0, -20.0])
    return y, I.event_pieces(y, challenger), I.event_pieces(y, comparator)


def test_one_removal_reverses_a_one_event_improvement():
    y, a, b = planted_pair()
    changed = I.changed_calls(y, a, b)
    assert changed["true_positive_gained"].tolist() == [2]
    loo = I.leave_one_out_loss(a, b, np.flatnonzero(y >= -6))
    assert (loo[:2] < 0).all() and loo[2] == 0
    search = I.minimum_removals(a, b, "esa_loss", np.arange(6))
    assert search["status"] == "exact_minimum"
    assert search["removals"] == 1 and search["removed"] == [2]


def test_minimum_removals_finds_two_when_one_is_not_enough():
    y = np.full(8, -20.0)
    y[:4] = -5.0
    challenger = y.copy()
    comparator = y.copy()
    comparator[[0, 1]] = -9.0
    a, b = I.event_pieces(y, challenger), I.event_pieces(y, comparator)
    search = I.minimum_removals(a, b, "esa_loss", np.arange(8))
    assert search["removals"] == 2 and search["removed"] == [0, 1]
    greedy = I.minimum_removals(a, b, "esa_loss", np.arange(8), max_exact=0)
    assert greedy["status"] == "greedy_upper_bound" and greedy["removals"] == 2


def test_removals_of_a_count_difference():
    n = 100
    y = np.full(n, -20.0)
    y[:3] = -5.0
    good, bad = np.zeros(n), np.zeros(n)
    good[[0, 1, 2]] = 3.0
    bad[[10, 11, 12, 13, 14]] = 3.0
    positive, fold = (y >= -6).astype(float), np.zeros(n)
    assert I.found_delta(good, bad, positive, fold) == 3
    loo = I.leave_one_out_found(good, bad, positive, fold, np.arange(3))
    assert loo.tolist() == [2, 2, 2]
    search = I.minimum_removals(good, bad, "high_risk_found", np.arange(3), fold, positive)
    assert search["removals"] == 3 and search["status"] == "greedy_upper_bound"


def test_no_sign_means_nothing_to_reverse():
    y, a, _ = planted_pair()
    assert I.minimum_removals(a, a, "esa_loss", np.arange(6))["status"] == "no_sign_to_reverse"


# Variation and calibration.


def test_partition_variation_summarises_partitions_side_by_side():
    base = np.array([10, 5, 2, 3.0, 12])
    better = np.array([11, 5, 1, 3.0, 12])
    sums = np.stack([np.stack([base, base]), np.stack([base, better])])  # partitions x procedures
    out = I.partition_variation(sums[:, :, None, :], ["persistence", "mine"])
    assert out["mine"]["partitions"] == 2
    assert out["mine"]["favourable"] == 1 and out["mine"]["max_delta"] == 0


def test_probability_calibration_of_calibrated_and_overconfident_scores():
    rng = np.random.default_rng(6)
    p = rng.uniform(0, 0.4, 20000)
    y = np.where(rng.random(p.size) < p, -5.0, -20.0)
    good = I.probability_calibration(y, p)
    assert good["expected_positives"] == pytest.approx(good["positives"], rel=0.05)
    bad = I.probability_calibration(y, np.clip(p * 2, 0, 1))
    assert bad["brier"] > good["brier"]
    assert sum(b["n"] for b in good["quantile_bins"]) == p.size


# The script: status rules, ledger and saved reports.


def test_status_rules():
    assert S.hypothesis_status("esa_loss", -0.1, [-0.2, -0.05], 0.01, 0.05) == "supported"
    assert S.hypothesis_status("esa_loss", -0.1, [-0.2, 0.05], 0.3, 0.05) == "inconclusive"
    assert S.hypothesis_status("esa_loss", 0.2, [0.1, 0.3], 0.01, 0.05) == "contradicted"
    assert S.hypothesis_status("high_risk_found", -5, [-8, -2], 0.01, 0.05) == "contradicted"


def test_ledger_reports_a_mismatch():
    ledger = S.Ledger()
    assert ledger.add("same", 1.0, 1.0 + 1e-12, "x")
    assert not ledger.add("different", 1.0, 1.1, "x")
    assert [row["quantity"] for row in ledger.mismatches] == ["different"]


def test_npz_bytes_are_reproducible(tmp_path):
    arrays = {"b": np.arange(5), "a": np.array(["x", "yy"])}
    S.write_npz(tmp_path / "one.npz", arrays)
    S.write_npz(tmp_path / "two.npz", dict(reversed(arrays.items())))
    assert (tmp_path / "one.npz").read_bytes() == (tmp_path / "two.npz").read_bytes()
    assert np.array_equal(S.read_npz(tmp_path / "one.npz")["b"], arrays["b"])


def test_saved_reports_agree_with_the_packages_and_count_events_once():
    path = S.REPORTS / "inference.json"
    if not path.is_file():
        pytest.skip("run scripts/r4_inference.py --local first")
    report = S.read_json(path)
    assert report["reconciliation"]["mismatches"] == []
    assert report["reconciliation"]["checked"] > 100
    assert [report["primary"][k]["positives"] for k in ("H1", "H2", "H3")] == [66, 66, 66]
    assert {c["status"] for c in report["claims"]} <= set(S.STATUSES)
    assert report["primary"]["H1"]["events"] == 8293
    saved = S.read_npz(S.OUT / "labels.npz")
    assert np.unique(saved["development_event_id"]).size == 8293
    assert int((saved["official_final_risk"] >= -6).sum()) == 150
