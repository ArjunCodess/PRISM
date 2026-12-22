import json

import alert_audit as a
import numpy as np
import pytest
import selector as s
from fmts_remedies import decision_cost, exact_esa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

_, BASE = s.read_config()


@pytest.fixture(scope="module")
def runs():
    return {name: s.load_run(name)[0] for name in (*a.ROTATIONS, a.OFFICIAL_RUN)}


@pytest.fixture(scope="module")
def built():
    return a.build()


def relabel(parts, names, rng):
    """Copy of ``parts`` with new outcomes in ``names``: half high-risk, half on the atom."""
    out = {name: dict(rows) for name, rows in parts.items()}
    for name in names:
        size = out[name]["y"].size
        out[name]["y"] = np.where(rng.random(size) < 0.5, rng.uniform(-6, 0, size), -30.0)
    return out


# The fitted thresholds must not depend on any label outside the fit parts.


@pytest.mark.parametrize("run", [*a.ROTATIONS, a.OFFICIAL_RUN])
def test_test_and_official_labels_leave_every_fitted_number_unchanged(runs, run):
    parts = runs[run]
    held_out = [name for name in ("test", "official") if name in parts]
    reference = a.fit_layers(parts)
    rng = np.random.default_rng(0)
    for _ in range(3):
        changed = relabel(parts, held_out, rng)
        assert np.array_equal(a.flatten(a.fit_layers(changed)), a.flatten(reference))
        for target in held_out:
            first = a.apply_rules(parts[target], reference, BASE)[0]
            second = a.apply_rules(changed[target], a.fit_layers(changed), BASE)[0]
            assert all(np.array_equal(first[k], second[k]) for k in first)


@pytest.mark.parametrize("part", ["selector", "calibration"])
def test_fit_part_labels_do_move_the_thresholds(runs, part):
    """The invariance check above would catch a leak: fit-part labels are read."""
    parts = runs["id_rotation0"]
    changed = relabel(parts, [part], np.random.default_rng(1))
    assert not np.array_equal(a.flatten(a.fit_layers(changed)), a.flatten(a.fit_layers(parts)))


def test_score_run_reads_no_target_label(runs):
    parts = runs["id_rotation1"]
    _, alerts, reviews, probability, _, forecasts = a.score_run(parts, "test", BASE)
    changed = relabel(parts, ["test"], np.random.default_rng(2))
    _, alerts2, reviews2, probability2, _, forecasts2 = a.score_run(changed, "test", BASE)
    for first, second in ((alerts, alerts2), (reviews, reviews2), (forecasts, forecasts2)):
        assert all(np.array_equal(first[k], second[k]) for k in first)
    assert all(np.array_equal(probability[k], probability2[k]) for k in probability)


# Rules.


def test_cost_threshold_and_review_band_follow_the_costs():
    assert a.cost_threshold(BASE) == pytest.approx(1 / 21)
    low, high = a.review_band(BASE)
    assert (low, high) == pytest.approx((0.0125, 0.75))
    # At each edge the two neighbouring actions have equal expected cost.
    assert BASE["false_negative_cost"] * low == pytest.approx(BASE["review_cost"])
    assert BASE["false_positive_cost"] * (1 - high) == pytest.approx(BASE["review_cost"])


def test_conformal_threshold_rank():
    scores = np.arange(9.0)
    assert a.conformal_threshold(scores, 0.8) == 1.0  # k = floor(10 * 0.2) = 2
    assert a.conformal_threshold(scores, 0.9) == 0.0  # k = 1
    assert a.conformal_threshold(scores, 0.95) == -np.inf  # k = 0: too few events
    assert a.conformal_threshold(np.arange(19.0), 0.95) == 0.0


def test_conformal_threshold_reaches_its_recall_on_average():
    rng = np.random.default_rng(3)
    for n, target in ((13, 0.8), (26, 0.9), (40, 0.95)):
        hits = []
        for _ in range(4000):
            draw = rng.normal(size=n + 1)
            hits.append(draw[-1] >= a.conformal_threshold(draw[:-1], target))
        assert np.mean(hits) >= target - 0.01


def test_budget_threshold_is_the_lowest_allowed_cut():
    rng = np.random.default_rng(4)
    negatives = np.round(rng.normal(size=500), 1)  # many ties
    for budget in (0.01, 0.02, 0.05):
        t = a.budget_threshold(negatives, budget)
        assert np.mean(negatives >= t) <= budget
        lower = np.unique(negatives[negatives < t])
        if lower.size:
            assert np.mean(negatives >= lower[-1]) > budget
    assert a.budget_threshold(np.zeros(10), 0.05) > 0  # ties at the top exceed the budget


def test_alert_forecast_sets_the_class_and_esa_counts_match():
    rng = np.random.default_rng(5)
    y = np.where(rng.random(400) < 0.1, rng.uniform(-6, -2, 400), rng.uniform(-30, -6.5, 400))
    value = rng.uniform(-30, -1, 400)
    alert = rng.random(400) < 0.2
    forecast = a.alert_forecast(alert, value)
    assert np.all(forecast[alert] >= -6) and np.all(forecast[~alert] == -6.001)
    assert np.all(forecast[alert] == np.maximum(value[alert], -6))
    row = a.rule_metrics(y, alert, forecast, BASE)
    esa = exact_esa(y, forecast)
    assert (row["tp"], row["fp"], row["fn"]) == (esa["tp"], esa["fp"], esa["fn"])
    assert row["esa_loss"] == esa["esa_loss"]
    expected = (20 * row["fn"] + row["fp"]) / y.size
    assert row["decision_cost"] == pytest.approx(expected)


def test_review_events_cost_a_quarter_and_are_neither_hit_nor_miss():
    y = np.array([-5.0, -5.0, -20.0, -20.0])
    alert = np.array([True, False, True, False])
    review = np.array([False, True, False, True])
    row = a.rule_metrics(y, alert, a.alert_forecast(alert, y), BASE, review)
    assert (row["tp"], row["fn"], row["fp"], row["reviews"]) == (1, 0, 1, 2)
    assert row["decision_cost"] == pytest.approx((0 + 0.25 + 1 + 0.25) / 4)
    assert "esa_loss" not in row


def test_logistic_matches_sklearn_on_standardised_features():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(600, 3)) * [1, 5, 0.1] + [0, 3, -1]
    positive = rng.random(600) < 1 / (1 + np.exp(-(x[:, 0] - 3)))
    model = a.fit_logistic(x, positive, 1.0)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    reference = LogisticRegression(C=1.0, tol=1e-12, max_iter=10_000).fit(z, positive)
    assert model["theta"][0] == pytest.approx(reference.intercept_[0], abs=1e-6)
    assert model["theta"][1:] == pytest.approx(reference.coef_[0], abs=1e-6)


def test_weighted_auc_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(7)
    score = rng.integers(0, 20, 300).astype(float)
    positive = rng.random(300) < 0.2 + score / 40
    groups = np.unique(score, return_inverse=True)[1]
    assert a.weighted_auc(groups, positive, np.ones(300)) == pytest.approx(
        roc_auc_score(positive, score)
    )
    weights = rng.integers(0, 4, 300)
    repeated = np.repeat(np.arange(300), weights)
    assert a.weighted_auc(groups, positive, weights.astype(float)) == pytest.approx(
        roc_auc_score(positive[repeated], score[repeated])
    )


def test_identical_rule_has_a_zero_interval():
    rng = np.random.default_rng(8)
    y = np.where(rng.random(300) < 0.1, -5.0, -20.0)
    base_alert = rng.random(300) < 0.1
    alerts = {a.BASELINE: base_alert, "guarded_at_-6": base_alert.copy(), "other": ~base_alert}
    forecasts = {k: a.alert_forecast(v, np.full(300, -5.5)) for k, v in alerts.items()}
    costs = {k: decision_cost(y, f, BASE) for k, f in forecasts.items()}
    scores = {"persistence": rng.normal(size=300), "x": rng.normal(size=300)}
    cfg = {**a.CONFIG, "bootstrap": 200}
    contrasts, auc = a.bootstrap(y, alerts, forecasts, costs, scores, [150, 150], cfg)
    same = contrasts[a.BASELINE]["guarded_at_-6"]
    for metric in ("recall", "false_alarms_per_1000", "decision_cost", "esa_loss"):
        assert same[metric]["ci95"] == [0.0, 0.0]
    again = a.bootstrap(y, alerts, forecasts, costs, scores, [150, 150], cfg)
    assert again[0] == contrasts and again[1] == auc


# The written report.


def test_pooled_blocks_score_every_event_once(runs):
    with np.load(s.ARRAYS / "events.npz", allow_pickle=False) as data:
        ids = data["event_id"]
    order = np.concatenate([runs[name]["test"]["event_id"] for name in a.ROTATIONS])
    assert np.array_equal(np.sort(order), np.sort(ids))


def test_report_counts_and_baseline(built):
    report = built[0]
    pooled = report["pooled_id_test"]
    assert (pooled["events"], pooled["high_events"]) == (8293, 66)
    native = pooled["native_forecasts"]["persistence"]
    rule = pooled["rules"][a.BASELINE]
    for key in ("tp", "fp", "fn", "esa_loss", "decision_cost"):
        assert rule[key] == native[key]
    official = report["official_transfer"]
    assert (official["events"], official["high_events"]) == (2167, 150)
    assert set(pooled["rules"]) == set(a.rule_names())
    assert report["decision"]["primary_rule"] == "logistic_platt_cost"


def test_conformal_rules_meet_their_targets_on_the_pooled_blocks(built):
    rules = built[0]["pooled_id_test"]["rules"]
    for score in a.NATIVE:
        for target in a.CONFIG["recall_targets"]:
            assert rules[f"{score}_conformal_recall{a.percent(target)}"]["recall"] >= target - 0.05


def test_written_files_reproduce_byte_for_byte(built):
    files = a.outputs(*built)
    for path, text in files.items():
        assert path.read_bytes() == text.encode("utf-8"), path
    again = a.outputs(*a.build())
    assert again == files
    json.loads(files[a.REPORT])
