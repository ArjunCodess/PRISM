import numpy as np
import pytest
import r4_risk_control as RC


def _family(positives=80, negatives=400, seed=0):
    """Score thresholds on a population where positives score higher."""
    rng = np.random.default_rng(seed)
    positive = np.r_[np.ones(positives, bool), np.zeros(negatives, bool)]
    score = rng.normal(size=positive.size) + 3 * positive
    labels, matrix = RC.score_family(score, [3.0, 2.0, 1.0, 0.0], floor=-10.0)
    return labels, matrix, positive


def test_bound_and_required_positives():
    # The textbook case: 29 positives with no miss are the first to get below 10%.
    assert RC.min_positives(0.1, 0.05) == 29
    assert RC.upper_bound(0, 29, 0.05) <= 0.1 < RC.upper_bound(0, 28, 0.05)
    assert RC.upper_bound(5, 5, 0.05) == 1.0
    assert RC.min_positives(0.1, 0.05, 14) == 54
    n = RC.min_positives(0.1, 0.05, 14)
    assert RC.upper_bound(0, n, 0.05 / 14) <= 0.1 < RC.upper_bound(0, n - 1, 0.05 / 14)


def test_families_are_nested_and_end_with_everyone():
    labels, matrix, _ = _family()
    RC.check_family(matrix)
    assert labels[-1] == "everyone" and matrix[-1].all()
    _, fraction = RC.fraction_family(
        np.arange(100.0), np.arange(100) % 2, np.arange(100), [0.5, 0.1]
    )
    RC.check_family(fraction)
    assert fraction[:-1].sum(axis=1).tolist() == [10, 50]
    with pytest.raises(ValueError, match="nested"):
        RC.check_family(np.array([[True, False], [False, True], [True, True]]))
    with pytest.raises(ValueError, match="every event"):
        RC.check_family(np.array([[False, False], [True, False]]))


def test_referring_everyone_is_infeasible_not_success():
    # Every rule short of everyone misses all positives.
    matrix = np.array([np.zeros(200, bool), np.ones(200, bool)])
    positive = np.arange(200) < 100
    for method in RC.METHODS:
        selection = RC.select(matrix, positive, 0.1, 0.05, method)
        assert selection.state == RC.INFEASIBLE and selection.index is None
        assert "referring every event" in selection.reason


def test_a_rule_that_reviews_all_calibration_events_is_not_success():
    matrix = np.ones((2, 100), bool)
    selection = RC.select(matrix, np.ones(100, bool), 0.1, 0.05, "bonferroni")
    assert selection.state == RC.INFEASIBLE


def test_too_few_positives_is_infeasible_even_with_zero_misses():
    n = 100
    positive = np.arange(n) < 28
    matrix = np.array([positive, np.ones(n, bool)])  # a perfect rule
    for method in ("bonferroni", "sequential"):
        selection = RC.select(matrix, positive, 0.1, 0.05, method)
        assert selection.state == RC.INFEASIBLE
        assert "needs 29" in selection.reason
    assert RC.select(matrix, positive, 0.1, 0.05, "empirical").state == RC.FEASIBLE
    positive = np.arange(n) < 29
    matrix = np.array([positive, np.ones(n, bool)])
    assert RC.select(matrix, positive, 0.1, 0.05, "bonferroni").state == RC.FEASIBLE
    none = RC.select(matrix, np.zeros(n, bool), 0.1, 0.05, "empirical")
    assert none.state == RC.INFEASIBLE and "no high-risk event" in none.reason


def test_certified_rules_are_never_less_burdensome_than_empirical():
    labels, matrix, positive = _family()
    chosen = {m: RC.select(matrix, positive, 0.1, 0.05, m) for m in RC.METHODS}
    assert all(s.state == RC.FEASIBLE for s in chosen.values())
    assert chosen["empirical"].index <= chosen["sequential"].index <= chosen["bonferroni"].index
    assert chosen["bonferroni"].bound <= 0.1
    assert chosen["bonferroni"].level == pytest.approx(0.05 / (len(labels) - 1))
    assert chosen["empirical"].bound is None


def test_sequential_stops_at_the_first_failure():
    # Miss counts from the least to the most burdensome rule; index 1 fails.
    selection = RC.choose([0, 9, 0, 0], 40, [False, False, False, True], 0.1, 0.05, "sequential")
    assert selection.index == 2


def test_selection_sees_calibration_labels_only():
    _, matrix, positive = _family()
    event_id = np.arange(positive.size)
    calibration = RC.calibration_split(event_id, 0.5, 42)
    changed = positive.copy()
    changed[~calibration] = ~changed[~calibration]
    for method in RC.METHODS:
        first = RC.select(matrix[:, calibration], positive[calibration], 0.2, 0.05, method)
        second = RC.select(matrix[:, calibration], changed[calibration], 0.2, 0.05, method)
        assert first == second
    with pytest.raises(ValueError, match="one label per calibration event"):
        RC.select(matrix[:, calibration], positive, 0.1, 0.05, "empirical")


def test_split_is_label_free_disjoint_and_stable():
    event_id = np.arange(1000, 2001)
    mask = RC.calibration_split(event_id, 0.5, 42)
    assert mask.sum() == round(0.5 * event_id.size)
    order = np.random.default_rng(3).permutation(event_id.size)
    assert np.array_equal(RC.calibration_split(event_id[order], 0.5, 42), mask[order])
    assert not np.array_equal(RC.calibration_split(event_id, 0.5, 43), mask)


def test_fraction_queues_do_not_depend_on_labels():
    score = np.random.default_rng(0).normal(size=300)
    args = (score, np.arange(300) % 5, np.arange(300), [0.05, 0.2])
    _, first = RC.fraction_family(*args)
    _, second = RC.fraction_family(*args)
    assert np.array_equal(first, second)  # the signature has no label argument


def test_evaluation_counts():
    reviewed = np.array([True, True, True, False, False])
    positive = np.array([True, True, False, True, False])
    baseline = np.array([True, False, False, False, False])
    row = RC.evaluate_rule(reviewed, positive, baseline)
    assert (row["found"], row["misses"], row["false_referrals"]) == (2, 1, 1)
    assert (row["additional_found"], row["additional_false_referrals"]) == (1, 1)
    assert row["additional_reviews"] == 2 and row["reviews_per_additional_found"] == 2
    assert row["miss_rate_ci"][0] < 1 / 3 < row["miss_rate_ci"][1]


def test_simulated_coverage_controls_the_certified_rule():
    _, matrix, positive = _family(positives=200, negatives=800)
    result = RC.simulate(matrix, positive, 600, 0.1, 0.05, 400, np.random.default_rng(0))
    for method in ("bonferroni", "sequential"):
        assert result[method]["violation_fraction"] <= 0.08
    assert result["empirical"]["violation_fraction"] >= result["sequential"]["violation_fraction"]
