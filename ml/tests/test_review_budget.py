import subprocess
import sys
from itertools import combinations

import numpy as np
import pytest
from review_budget import (
    BUDGET_PERCENTS,
    OUTPUT,
    PREDICTIONS,
    RANKINGS,
    ROOT,
    SPLITS,
    doubled_midranks,
    evaluate,
    load,
    review_order,
    review_scores,
    tie_sensitivity,
    upper_tail,
)
from scipy.stats import hypergeom, rankdata


def synthetic(n=100, high=5, misses=4, seed=0):
    rng = np.random.default_rng(seed)
    persistence = rng.uniform(-29, -7, n)
    persistence[:high] = -5.0
    y = np.full(n, -30.0)
    y[high : high + misses] = -6.0
    return {
        "event_id": rng.permutation(n),
        "y": y,
        "persistence": persistence,
        "direct": rng.uniform(-29, -7, n),
        "guarded": np.where(persistence >= -6, persistence, -30.0),
    }


def test_midranks_match_scipy_and_combination_is_symmetric():
    a, b = np.array([-30, -30, -7, -9, -30]), np.array([1.0, 2, 2, 0, 5])
    assert (doubled_midranks(a) == 2 * rankdata(a)).all()
    assert (review_scores(a, b)["combined"] == review_scores(b, a)["combined"]).all()


def test_tail_matches_enumeration_and_scipy():
    for observed in range(-1, 5):
        draws = list(combinations(range(7), 4))
        share = sum(sum(i < 3 for i in d) >= observed for d in draws) / len(draws)
        assert float(upper_tail(7, 3, 4, observed)) == pytest.approx(share)
    assert float(upper_tail(1989, 35, 216, 9)) == pytest.approx(
        hypergeom.sf(8, 1989, 35, 216), rel=1e-9
    )


def test_tie_bounds_match_enumeration():
    score = np.array([9, 5, 5, 5, 5, 1])
    miss = np.array([True, True, False, True, False, True])
    order = review_order(score, np.arange(6))
    ties = tie_sensitivity(score, miss, order, 3)
    captures = [1 + miss[list(pair)].sum() for pair in combinations(range(1, 5), 2)]
    assert (ties["min"], ties["max"]) == (min(captures), max(captures))
    assert ties["mean"] == pytest.approx(np.mean(captures))
    assert (ties["tied_at_boundary"], ties["taken_from_tie"]) == (4, 2)


def test_ties_follow_event_id_not_row_order():
    ids = np.array([30, 10, 20])
    assert ids[review_order(np.zeros(3), ids)].tolist() == [10, 20, 30]
    data = synthetic()
    data["persistence"][5:] = -30.0
    shuffle = np.random.default_rng(1).permutation(len(data["y"]))
    assert evaluate(data) == evaluate({key: value[shuffle] for key, value in data.items()})


def test_guarded_high_calls_are_excluded_and_boundary_is_high():
    data = synthetic()
    data["y"][:5] = -4.0
    result = evaluate(data)
    assert (result["guarded_low_calls"], result["guarded_high_calls"]) == (95, 5)
    assert (result["reported_high_events"], result["misses_before_review"]) == (9, 4)


def test_no_misses_no_candidates_and_zero_budget():
    result = evaluate(synthetic(misses=0))["budgets"]["10"]["rankings"]["combined"]
    assert result["capture_fraction"] is None and result["random_tail_probability"] == 1
    result = evaluate(synthetic(n=20, high=20, misses=0))
    assert all(row["reviews"] == 0 for row in result["budgets"].values())
    row = evaluate(synthetic(n=50))["budgets"]["1"]
    assert row["reviews"] == 0 and row["rankings"]["direct"]["residual_misses"] == 4


def test_budget_is_capped_at_candidates():
    row = evaluate(synthetic(n=100, high=90, misses=4))["budgets"]["20"]
    assert (row["requested_reviews"], row["reviews"]) == (20, 10)
    assert all(r["residual_misses"] == 0 for r in row["rankings"].values())


@pytest.mark.parametrize("field,value", [("direct", np.nan), ("y", np.inf), ("guarded", -30.0)])
def test_invalid_inputs_are_rejected(field, value):
    data = synthetic()
    data[field][0] = value
    with pytest.raises(ValueError):
        evaluate(data)


def test_duplicate_events_are_rejected():
    data = synthetic()
    data["event_id"][0] = data["event_id"][1]
    with pytest.raises(ValueError, match="unique"):
        evaluate(data)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, None])
def test_missing_or_nonfinite_event_id_is_rejected(value):
    data = synthetic()
    data["event_id"] = data["event_id"].astype(float if value is not None else object)
    data["event_id"][5] = value
    with pytest.raises(ValueError, match="event_id"):
        evaluate(data)


def test_missing_event_id_field_is_rejected():
    data = synthetic()
    del data["event_id"]
    with pytest.raises(ValueError, match="event_id"):
        evaluate(data)


def test_outcome_permutation_recovers_random_expectation():
    data = synthetic(n=200, high=0, misses=20)
    rng = np.random.default_rng(3)
    captured = {name: [] for name in RANKINGS}
    boundary = set()
    for _ in range(400):
        row = evaluate({**data, "y": rng.permutation(data["y"])})["budgets"]["20"]
        for name in RANKINGS:
            result = row["rankings"][name]
            captured[name].append(result["captured"])
            ties = result["tie_break_captures"]
            boundary.add((name, ties["tied_at_boundary"], ties["taken_from_tie"]))
    assert len(boundary) == len(RANKINGS)
    for values in captured.values():
        assert np.mean(values) == pytest.approx(4.0, abs=0.4)


def test_tracked_rows_are_consistent():
    for filename in SPLITS.values():
        result = evaluate(load(PREDICTIONS / filename))
        assert list(result["budgets"]) == [str(p) for p in BUDGET_PERCENTS]
        for row in result["budgets"].values():
            assert row["reviews"] == row["requested_reviews"] <= result["guarded_low_calls"]
            for r in row["rankings"].values():
                ties = r["tie_break_captures"]
                assert ties["min"] <= r["captured"] <= ties["max"]
                assert r["captured"] + r["residual_misses"] == result["misses_before_review"]


def test_cli_replay_matches_tracked_report(tmp_path):
    for name in ("first.json", "second.json"):
        subprocess.run(
            [sys.executable, "ml/src/review_budget.py", "--output", str(tmp_path / name)],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    first = (tmp_path / "first.json").read_bytes()
    assert first == (tmp_path / "second.json").read_bytes()
    assert first == OUTPUT.read_bytes()
