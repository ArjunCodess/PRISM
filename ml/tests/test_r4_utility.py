import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import r4_metrics as M
import r4_utility as U

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/r4_utility.py"


def _script():
    # The script shares its name with the module, so it is loaded under another one.
    spec = importlib.util.spec_from_file_location("r4_utility_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _population(n=240, seed=0, folds=3):
    rng = np.random.default_rng(seed)
    positive = rng.random(n) < 0.1
    # Coarse scores, so that ties straddle the budget cut.
    score = np.round(rng.normal(size=n) + 1.5 * positive)
    return score, positive, np.arange(n) % folds, np.arange(n) + 100


def _as_risk(positive):
    return np.where(positive, -5.0, -30.0)


@pytest.mark.parametrize("budget", [0.01, 0.05, 0.1, 0.2, 1.0])
def test_found_matches_the_protocol_scorer(budget):
    score, positive, fold, _ = _population()
    expected = M.review_found(_as_risk(positive), score, fold, budget)["found"]
    got = U.found_draws(score, positive, fold, np.ones((1, score.size)), [budget])[0, 0]
    assert got == pytest.approx(expected, abs=1e-12)


def test_queue_has_the_exact_budget_in_every_block():
    score, _, fold, event_id = _population()
    mask = U.queue_mask(score, fold, event_id, 0.05)
    for block in np.unique(fold):
        assert mask[fold == block].sum() == M.review_count((fold == block).sum(), 0.05)
    assert mask.sum() == U.reviewed_count(fold, 0.05)
    assert U.queue_mask(score, fold, event_id, 0).sum() == 0


def test_ties_are_broken_by_event_id_independently_of_row_order():
    event_id = np.array([50, 10, 40, 20, 30, 60])
    score = np.zeros(6)
    fold = np.zeros(6)
    mask = U.queue_mask(score, fold, event_id, 0.5)
    assert sorted(event_id[mask].tolist()) == [10, 20, 30]
    order = np.random.default_rng(1).permutation(6)
    shuffled = U.queue_mask(score[order], fold, event_id[order], 0.5)
    assert sorted(event_id[order][shuffled].tolist()) == [10, 20, 30]


def test_tie_summary_bounds_every_tie_order():
    # One event above the cut, then four tied for two slots, two of them high.
    score = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    positive = np.array([True, True, True, False, False, False])
    summary = U.tie_summary(score, positive, np.zeros(6), np.arange(6), 0.5)
    assert (summary["min"], summary["max"]) == (1, 3)
    assert summary["expected"] == pytest.approx(2.0)
    assert summary["event_id_order"] == 3
    assert summary["events_tied_at_cut"] == 4
    assert summary["slots_filled_from_ties"] == 2


def test_no_tie_reports_no_ordering_choice():
    score = np.arange(10.0)
    summary = U.tie_summary(score, score > 7, np.zeros(10), np.arange(10), 0.2)
    assert summary["min"] == summary["max"] == summary["event_id_order"] == 2
    assert summary["events_tied_at_cut"] == 0


def test_cost_and_break_even():
    # 100 events, 10 high, 20 reviewed, 8 found: perfect reviewer against referral-as-action.
    perfect = U.cost_per_1000(8, 20, 10, 100, 20, 0.25, detect=1.0, false_action=0.0)
    assert perfect == pytest.approx(10 * (20 * 2 + 0.25 * 20))
    action = U.cost_per_1000(8, 20, 10, 100, 20, 0.25)
    assert action == pytest.approx(10 * (20 * 2 + 12 + 5))
    ratio = U.break_even_ratio(20, 8, 0.25)
    none = U.cost_per_1000(0, 0, 10, 100, ratio, 0.25)
    assert U.cost_per_1000(8, 20, 10, 100, ratio, 0.25) == pytest.approx(none)
    assert U.break_even_ratio(10, 0, 0.25) is None


def test_queue_analysis_contrasts_and_reviewer_scaling():
    score, positive, fold, event_id = _population()
    scores = {"latest_risk": score, "history": score + np.linspace(0, 0.3, score.size)}
    queue = U.queue_analysis(
        scores, positive, fold, event_id, [0.05, 0.2], [["history", "latest_risk"]], 200, 42
    )
    entry = queue["budgets"]["0.05"]
    for ranking in entry["rankings"].values():
        assert ranking["found"] + ranking["false_referrals"] == pytest.approx(entry["reviewed"])
    difference = entry["contrasts"]["history_minus_latest_risk"]["found_difference"]
    expected = entry["rankings"]["history"]["found"] - entry["rankings"]["latest_risk"]["found"]
    assert difference == pytest.approx(expected)
    reviewer = U.reviewer_table(queue, [0.8])["0.05"]["0.8"]
    assert reviewer["detected"]["history"]["value"] == pytest.approx(
        0.8 * entry["rankings"]["history"]["found"]
    )


def test_cost_differences_keep_their_sign_at_equal_workload():
    score, positive, fold, event_id = _population()
    scores = {"latest_risk": score, "history": score + 2 * positive}
    contrasts = [["history", "latest_risk"]]
    queue = U.queue_analysis(scores, positive, fold, event_id, [0.05, 0.1], contrasts, 100, 42)
    costs = {
        "curve_budgets": [0, 0.05, 0.1],
        "false_negative_to_false_positive": [1, 20, 500],
        "review_to_false_positive": [0, 5],
        "reviewer_accuracy": [1.0, 0.5],
    }
    result = U.cost_analysis(scores, positive, fold, queue, costs, 0.05)
    for rows in result["difference_at_primary_budget"]["history_minus_latest_risk"].values():
        assert all(row["cost_difference_per_1000"] < 0 for row in rows)
        assert all(row["ci"][0] <= row["ci"][1] for row in rows)


def test_prevalence_factors_hit_the_target_and_keep_the_total():
    positive = np.r_[np.ones(10, bool), np.zeros(990, bool)]
    factor = U.prevalence_factors(positive, 0.07)
    assert factor.sum() == pytest.approx(1000)
    assert factor[positive].sum() / factor.sum() == pytest.approx(0.07)
    with pytest.raises(ValueError):
        U.prevalence_factors(np.zeros(5, bool), 0.1)


def test_prevalence_scenario_at_the_source_reproduces_the_observed_recall():
    score, positive, fold, event_id = _population(n=600, folds=2)
    scores = {"latest_risk": score, "history": score + positive}
    target = {"source": float(positive.mean())}
    result = U.prevalence_scenario(
        scores, positive, fold, [0.1], target, [["history", "latest_risk"]], 100, 42
    )
    recall = result["targets"]["source"]["budgets"]["0.1"]["recall"]
    for name, values in scores.items():
        found = M.review_found(_as_risk(positive), values, fold, 0.1)["found"]
        assert recall[name] == pytest.approx(found / positive.sum(), abs=1e-12)


def test_report_is_byte_reproducible_and_selection_ignores_other_labels():
    script = _script()
    config = json.loads(script.CONFIG_PATH.read_text(encoding="utf-8"))
    data = script.synthetic_data()
    first = script.build_report(data, config, {}, draws=40, simulations=20)
    again = script.build_report(script.synthetic_data(), config, {}, draws=40, simulations=20)
    assert script.render(first) == script.render(again)

    # Official labels and the evaluation half of development must not move any selection.
    settings = config["risk_control"]
    calibration = script.RC.calibration_split(
        data["development"]["event_id"], settings["calibration_fraction"], settings["split_seed"]
    )
    changed = script.synthetic_data()
    changed["official"]["high"] = ~changed["official"]["high"]
    high = changed["development"]["high"]
    high[~calibration] = np.roll(high[~calibration], 7)
    after = script.risk_section(changed, config, 20)

    def chosen(section):
        fraction = f"{settings['calibration_fraction']:g}"
        rows = section["split"][fraction]["targets"]["0.1"]
        return {(f, m): (r["state"], r["rule"]) for f, v in rows.items() for m, r in v.items()}

    assert chosen(after) == chosen(first["risk_control"])

    unchanged = script.synthetic_data()
    unchanged["official"]["high"] = ~unchanged["official"]["high"]
    transfer = script.risk_section(unchanged, config, 20)["development_to_official"]
    for target, families in transfer.items():
        for family, methods in families.items():
            for method, row in methods.items():
                before = first["risk_control"]["development_to_official"][target][family][method]
                assert (row["state"], row["rule"]) == (before["state"], before["rule"])
