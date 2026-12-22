"""Calibrated and conformal alerting for the ESA high-risk class (final risk >= -6).

The audit reads the saved selector forecasts (``ml/artifacts/selector``) and fits no base model.
Every alert layer is fitted on the selector and calibration parts of one run only. The base
models never saw those labels in the event-ID rotations: ``selector.fit_run`` passes training and
guard-validation labels to ``fmts_review.fit_systems`` and blanks the rest. Each rotation's test
block is scored with that rotation's layers and the five disjoint test blocks are pooled. The
official set is scored with layers fitted on the seed-42 redraw and is reported as descriptive
transfer only.

Functions that fit take the labels of the fit parts and nothing else. Functions that apply a rule
take no outcome.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from constants import HIGH_RISK_THRESHOLD, LOW_RISK_CLIP
from fmts_remedies import decision_cost, exact_esa
from scipy.special import expit
from selector import ARRAYS, load_run, read_config, render, resample, rounded
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "experiments/alert_audit.json"
ARTIFACTS = ROOT / "ml/artifacts/alert_audit"
ROTATIONS = tuple(f"id_rotation{r}" for r in range(5))
OFFICIAL_RUN = "redraw_seed42"

NATIVE = ("persistence", "guarded", "direct")
SCORES = (*NATIVE, "logistic")
FEATURES = ("persistence", "guarded", "direct", "logit_atom_probability", "log10_scaling")
BASELINE = "persistence_at_-6"
CONTRAST_BASELINES = (BASELINE, "guarded_at_-6")

# Fixed before any alert layer was scored. Nothing below is tuned on a test block.
CONFIG = {
    "fit_parts": ["selector", "calibration"],
    "logistic": {
        "features": list(FEATURES),
        "score_fit_part": "selector",
        "threshold_fit_part": "calibration",
        # L2 penalty on standardised coefficients, objective sum(log loss) + ||w||^2 / (2 C).
        "C": 1.0,
        "probability_clip": 1e-6,
    },
    "platt_ridge": 1e-6,
    "recall_targets": [0.8, 0.9, 0.95],
    "false_alarm_budgets": [0.01, 0.02, 0.05],
    # Alerted events carry max(value, -6). Persistence makes persistence_at_-6 equal the
    # persistence forecast itself. The first run used guarded; that loss is kept as a sensitivity.
    "value_forecast": "persistence",
    "sensitivity_value_forecast": "guarded",
    "bootstrap": 2000,
    "seed": 42,
    "decision_rule": {
        "primary_rule": "logistic_platt_cost",
        "baseline": BASELINE,
        "text": (
            "Claim that an alert rule beats persistence only if the 95% paired bootstrap interval "
            "for its pooled decision cost per event minus that of persistence_at_-6 lies below "
            "zero on the five event-ID test blocks. The primary rule is logistic_platt_cost; all "
            "other rules are screened with the same test, unadjusted, as exploratory results."
        ),
    },
}


def cost_threshold(base):
    """Alert when the expected cost of a miss exceeds that of a false alarm."""
    fn, fp = base["false_negative_cost"], base["false_positive_cost"]
    return fp / (fn + fp)


def review_band(base):
    """Bayes rule with a review option: dismiss, review or alert by calibrated probability."""
    fn, fp, review = base["false_negative_cost"], base["false_positive_cost"], base["review_cost"]
    return review / fn, 1 - review / fp


def is_high(y):
    return np.asarray(y, dtype=float) >= HIGH_RISK_THRESHOLD


# Fitting. These functions are given the labels of the fit parts only.


def fit_logistic(x, positive, penalty):
    """Penalised logistic regression by Newton steps on standardised columns.

    The intercept is not penalised. Deterministic and free of solver defaults.
    """
    x = np.asarray(x, dtype=float).reshape(len(positive), -1)
    target = np.asarray(positive, dtype=float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    ridge = np.diag([0.0, *[penalty] * x.shape[1]])
    theta = np.zeros(z.shape[1])
    for _ in range(200):
        p = expit(z @ theta)
        gradient = z.T @ (p - target) + ridge @ theta
        hessian = (z * (p * (1 - p))[:, None]).T @ z + ridge + 1e-12 * np.eye(z.shape[1])
        step = np.linalg.solve(hessian, gradient)
        theta = theta - step
        if np.max(np.abs(step)) < 1e-10:
            break
    else:
        raise RuntimeError("logistic fit did not converge")
    return {"mean": mean, "scale": scale, "theta": theta}


def linear_score(model, x):
    x = np.asarray(x, dtype=float).reshape(-1, model["mean"].size)
    return model["theta"][0] + ((x - model["mean"]) / model["scale"]) @ model["theta"][1:]


def feature_matrix(rows, clip=CONFIG["logistic"]["probability_clip"]):
    p = np.clip(np.asarray(rows["atom_probability"], dtype=float), clip, 1 - clip)
    return np.column_stack(
        [
            rows["persistence"],
            rows["guarded"],
            rows["direct"],
            np.log(p / (1 - p)),
            np.log10(rows["scaling"]),
        ]
    )


def conformal_threshold(positive_scores, target):
    """Split-conformal lower bound on a new high-risk event's score.

    With ``n`` exchangeable high-risk scores and ``k = floor((n + 1) (1 - target))``, a new one
    falls strictly below the k-th smallest with probability at most ``k / (n + 1) <= 1 - target``.
    ``k = 0`` returns minus infinity: too few high-risk events, so every event is alerted.
    """
    values = np.sort(np.asarray(positive_scores, dtype=float))
    k = int(np.floor((values.size + 1) * (1 - target) + 1e-9))
    return float(values[k - 1]) if k >= 1 else float("-inf")


def budget_threshold(negative_scores, budget):
    """Lowest negative score at which at most ``budget`` of the fit negatives are alerted."""
    values = np.asarray(negative_scores, dtype=float)
    candidates = np.unique(values)
    share = np.array([np.mean(values >= c) for c in candidates])
    allowed = candidates[share <= budget + 1e-12]
    # Only reachable when ties at the top exceed the budget: alert above every fit negative.
    return float(allowed[0]) if allowed.size else float(np.nextafter(values.max(), np.inf))


def fit_score_layer(score, positive, cfg=CONFIG):
    score, positive = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    isotonic.fit(score, positive.astype(float))
    return {
        "events": int(score.size),
        "high_events": int(positive.sum()),
        "platt": fit_logistic(score[:, None], positive, cfg["platt_ridge"]),
        "isotonic": {
            "x": np.asarray(isotonic.X_thresholds_, dtype=float),
            "y": np.asarray(isotonic.y_thresholds_, dtype=float),
        },
        "conformal": {
            str(t): conformal_threshold(score[positive], t) for t in cfg["recall_targets"]
        },
        "budget": {
            str(b): budget_threshold(score[~positive], b) for b in cfg["false_alarm_budgets"]
        },
    }


def fit_rows(parts, names):
    return {
        key: np.concatenate([np.asarray(parts[name][key]) for name in names])
        for key in parts[names[0]]
    }


def fit_layers(parts, cfg=CONFIG):
    """All alert layers for one run. Reads labels of ``cfg['fit_parts']`` and nothing else."""
    fit = fit_rows(parts, cfg["fit_parts"])
    positive = is_high(fit["y"])
    layers = {name: fit_score_layer(fit[name], positive, cfg) for name in NATIVE}
    first = parts[cfg["logistic"]["score_fit_part"]]
    second = parts[cfg["logistic"]["threshold_fit_part"]]
    model = fit_logistic(feature_matrix(first), is_high(first["y"]), 1 / cfg["logistic"]["C"])
    layers["logistic"] = {
        "model": model,
        "score_fit": {
            "events": int(first["y"].size),
            "high_events": int(is_high(first["y"]).sum()),
        },
        **fit_score_layer(linear_score(model, feature_matrix(second)), is_high(second["y"]), cfg),
    }
    return layers


# Applying. These functions take no outcome.


def score_values(rows, layers):
    values = {name: np.asarray(rows[name], dtype=float) for name in NATIVE}
    values["logistic"] = linear_score(layers["logistic"]["model"], feature_matrix(rows))
    return values


def platt_probability(layer, score):
    return expit(linear_score(layer["platt"], np.asarray(score)[:, None]))


def isotonic_probability(layer, score):
    table = layer["isotonic"]
    return np.interp(score, table["x"], table["y"])


def percent(value):
    return f"{round(100 * value):d}"


def rule_names(cfg=CONFIG):
    names = [f"{name}_at_-6" for name in NATIVE]
    for score in SCORES:
        names += [f"{score}_platt_cost", f"{score}_isotonic_cost"]
        names += [f"{score}_conformal_recall{percent(t)}" for t in cfg["recall_targets"]]
        names += [f"{score}_false_alarm{percent(b)}pct" for b in cfg["false_alarm_budgets"]]
    return names


def review_rule_names():
    return [f"{score}_platt_review" for score in SCORES]


def apply_rules(rows, layers, base, cfg=CONFIG):
    """Alert masks, review masks and calibrated probabilities. Takes no outcome."""
    values = score_values(rows, layers)
    alerts = {f"{name}_at_-6": values[name] >= HIGH_RISK_THRESHOLD for name in NATIVE}
    reviews, probability = {}, {}
    cut = cost_threshold(base)
    low, high = review_band(base)
    for score in SCORES:
        layer, s = layers[score], values[score]
        p = platt_probability(layer, s)
        probability[score] = p
        alerts[f"{score}_platt_cost"] = p >= cut
        alerts[f"{score}_isotonic_cost"] = isotonic_probability(layer, s) >= cut
        for t in cfg["recall_targets"]:
            alerts[f"{score}_conformal_recall{percent(t)}"] = s >= layer["conformal"][str(t)]
        for b in cfg["false_alarm_budgets"]:
            alerts[f"{score}_false_alarm{percent(b)}pct"] = s >= layer["budget"][str(b)]
        name = f"{score}_platt_review"
        alerts[name], reviews[name] = p >= high, (p > low) & (p < high)
    return alerts, reviews, probability, values


def alert_forecast(alert, value):
    """Alerted events carry at least -6 and the rest are capped at -6.001 (Uriot's clip)."""
    return np.where(alert, np.maximum(value, HIGH_RISK_THRESHOLD), LOW_RISK_CLIP)


# Scoring.


def rule_metrics(y, alert, forecast, base, review=None, sensitivity_value=None):
    y = np.asarray(y, dtype=float)
    positive = is_high(y)
    review = np.zeros(y.size, bool) if review is None else review
    called = alert & ~review
    esa = exact_esa(y, forecast, HIGH_RISK_THRESHOLD)
    tp = int(np.sum(positive & called))
    fp = int(np.sum(~positive & called))
    fn = int(np.sum(positive & ~called & ~review))
    row = {
        "alerts": int(called.sum()),
        "reviews": int(review.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": tp / positive.sum() if positive.any() else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_alarm_rate": fp / (~positive).sum() if (~positive).any() else None,
        "false_alarms_per_1000": 1000 * fp / y.size,
        "decision_cost": float(decision_cost(y, forecast, base, review).mean()),
    }
    if not review.any():
        row.update({key: esa[key] for key in ("esa_loss", "f2", "high_mse")})
        if sensitivity_value is not None:
            other = exact_esa(y, alert_forecast(alert, sensitivity_value), HIGH_RISK_THRESHOLD)
            row["esa_loss_sensitivity_value"] = other["esa_loss"]
    return row


def weighted_auc(groups, positive, weights):
    """ROC AUC with tied scores counted half. ``groups`` are tie-group ranks of the score."""
    size = groups.max() + 1
    wp = np.bincount(groups, weights * positive, size)
    wn = np.bincount(groups, weights * ~positive, size)
    below = np.cumsum(wn) - wn
    total = wp.sum() * wn.sum()
    return float((wp * (below + 0.5 * wn)).sum() / total) if total > 0 else None


def ranking(y, scores):
    positive = is_high(y)
    result = {}
    for name, score in scores.items():
        groups = np.unique(score, return_inverse=True)[1]
        result[name] = {
            "roc_auc": weighted_auc(groups, positive, np.ones(y.size)),
            "average_precision": float(average_precision_score(positive, score)),
        }
    return result


def interval(draws):
    draws = np.asarray(draws, dtype=float)
    valid = np.isfinite(draws)
    return {
        "ci95": np.quantile(draws[valid], [0.025, 0.975]).tolist() if valid.any() else None,
        "undefined_draws": int((~valid).sum()),
    }


def bootstrap(y, alerts, forecasts, costs, scores, strata, cfg=CONFIG):
    """Paired event resamples, stratified by rotation, shared by every rule and metric."""
    weights = np.hstack(resample(strata, cfg["bootstrap"], cfg["seed"]))
    positive = is_high(y)
    names = list(alerts)
    called = np.column_stack([alerts[n] for n in names]).astype(float)
    tp = weights @ (called * positive[:, None])
    fp = weights @ (called * ~positive[:, None])
    fn = weights @ ((1 - called) * positive[:, None])
    squared = np.column_stack([(y - forecasts[n]) ** 2 * positive for n in names])
    n_pos, n_all = weights @ positive.astype(float), weights.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = tp / n_pos[:, None]
        f2 = 5 * tp / (5 * tp + 4 * fn + fp)
        loss = (weights @ squared) / n_pos[:, None] / f2
    loss = np.where(np.isfinite(loss) & (f2 > 0), loss, np.nan)
    false_alarms = 1000 * fp / n_all[:, None]
    cost = (weights @ np.column_stack([costs[n] for n in names])) / n_all[:, None]
    metrics = {
        "recall": recall,
        "false_alarms_per_1000": false_alarms,
        "decision_cost": cost,
        "esa_loss": loss,
    }
    contrasts = {}
    for baseline in CONTRAST_BASELINES:
        j = names.index(baseline)
        contrasts[baseline] = {
            name: {
                metric: interval(values[:, i] - values[:, j]) for metric, values in metrics.items()
            }
            for i, name in enumerate(names)
            if i != j
        }
    groups = {name: np.unique(s, return_inverse=True)[1] for name, s in scores.items()}
    auc = np.array(
        [[weighted_auc(groups[n], positive, w) for n in scores] for w in weights], dtype=float
    )
    first = list(scores).index("persistence")
    auc_contrast = {
        name: interval(auc[:, i] - auc[:, first])
        for i, name in enumerate(scores)
        if name != "persistence"
    }
    return contrasts, auc_contrast


def operating_points(y, scores, base):
    """Recall, false alarms and cost at every threshold equal to a high-risk event's score."""
    positive = is_high(y)
    rows = []
    for name, score in scores.items():
        for t in np.unique(score[positive])[::-1]:
            alert = score >= t
            tp, fp = int(np.sum(alert & positive)), int(np.sum(alert & ~positive))
            fn = int(positive.sum()) - tp
            cost = (base["false_negative_cost"] * fn + base["false_positive_cost"] * fp) / y.size
            rows.append(
                {
                    "score": name,
                    "threshold": float(t),
                    "alerts": int(alert.sum()),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "recall": float(tp / positive.sum()),
                    "precision": tp / (tp + fp),
                    "false_alarm_rate": float(fp / (~positive).sum()),
                    "decision_cost": cost,
                }
            )
    return rows


def calibration_check(y, probability, base, fit_rate):
    """Expected against observed high-risk counts, overall and by decision band."""
    positive = is_high(y)
    low, high = review_band(base)
    edges = [0.0, low, cost_threshold(base), high, 1.0]
    result = {}
    for name, p in probability.items():
        bands = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
            bands.append(
                {
                    "band": [lo, hi],
                    "events": int(mask.sum()),
                    "expected_high": float(p[mask].sum()),
                    "observed_high": int(positive[mask].sum()),
                }
            )
        result[name] = {
            "mean_probability": float(p.mean()),
            "observed_rate": float(positive.mean()),
            "expected_over_observed": float(p.sum() / positive.sum()) if positive.any() else None,
            "brier": float(np.mean((p - positive) ** 2)),
            "brier_fit_rate": float(np.mean((fit_rate - positive) ** 2)),
            "bands": bands,
        }
    return result


def describe_layers(layers):
    """Fitted thresholds as plain numbers. Infinite thresholds are written as strings."""

    def number(value):
        value = float(value)
        return value if np.isfinite(value) else ("-inf" if value < 0 else "inf")

    result = {}
    for name, layer in layers.items():
        row = {
            "fit_events": layer["events"],
            "fit_high_events": layer["high_events"],
            "platt": [number(v) for v in layer["platt"]["theta"]],
            "isotonic_steps": int(layer["isotonic"]["x"].size),
            "conformal": {k: number(v) for k, v in layer["conformal"].items()},
            "false_alarm_budget": {k: number(v) for k, v in layer["budget"].items()},
        }
        if "model" in layer:
            row["score_fit"] = layer["score_fit"]
            row["coefficients_standardised"] = dict(
                zip(("intercept", *FEATURES), layer["model"]["theta"].tolist(), strict=True)
            )
        result[name] = row
    return result


def flatten(layers):
    """Every fitted number in a stable order, for the label-invariance check."""
    values = []
    for name in sorted(layers):
        layer = layers[name]
        values += [layer["events"], layer["high_events"]]
        values += layer["platt"]["theta"].tolist()
        values += layer["isotonic"]["x"].tolist() + layer["isotonic"]["y"].tolist()
        values += [layer["conformal"][k] for k in sorted(layer["conformal"])]
        values += [layer["budget"][k] for k in sorted(layer["budget"])]
        if "model" in layer:
            values += layer["model"]["theta"].tolist() + layer["model"]["mean"].tolist()
            values += layer["model"]["scale"].tolist()
    return np.asarray(values, dtype=float)


# Runs.


def score_run(parts, target, base, cfg=CONFIG):
    """Fit the layers on the fit parts and apply them to ``target`` rows."""
    layers = fit_layers(parts, cfg)
    rows = parts[target]
    alerts, reviews, probability, values = apply_rules(rows, layers, base, cfg)
    value = rows[cfg["value_forecast"]]
    forecasts = {name: alert_forecast(alert, value) for name, alert in alerts.items()}
    return layers, alerts, reviews, probability, values, forecasts


def summarise(y, alerts, reviews, forecasts, base, sensitivity_value=None):
    table = {
        name: rule_metrics(y, alerts[name], forecasts[name], base, None, sensitivity_value)
        for name in alerts
        if name not in reviews
    }
    review = {
        name: rule_metrics(y, alerts[name], forecasts[name], base, reviews[name])
        for name in reviews
    }
    return table, review


def native_reference(y, rows, base):
    """The shipped forecasts scored as they are, without an alert layer."""
    return {
        name: rule_metrics(y, is_high(rows[name]), np.asarray(rows[name], float), base)
        for name in NATIVE
    }


def decide(contrasts, cfg=CONFIG):
    rule = cfg["decision_rule"]
    against = contrasts[rule["baseline"]]

    def beats(name):
        ci = against[name]["decision_cost"]["ci95"]
        return ci is not None and ci[1] < 0

    winners = sorted(name for name in against if beats(name))
    primary = rule["primary_rule"]
    return {
        "rule": rule["text"],
        "primary_rule": primary,
        "primary_decision_cost_minus_baseline_ci95": against[primary]["decision_cost"]["ci95"],
        "primary_beats_persistence": beats(primary),
        "rules_with_interval_below_zero": winners,
        "conclusion": (
            "the primary rule beats persistence under the fixed rule"
            if beats(primary)
            else "no demonstrated advantage over persistence for the primary rule"
        ),
    }


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_summary(name, parts, base):
    """Fit one run's layers, apply them to its test block and keep what the pool needs."""
    layers, alerts, reviews, probability, values, forecasts = score_run(parts, "test", base)
    y = parts["test"]["y"]
    table, _ = summarise(y, alerts, reviews, forecasts, base)
    fit_rate = float(is_high(fit_rows(parts, CONFIG["fit_parts"])["y"]).mean())
    described = describe_layers(layers)
    summary = {
        "test_events": int(y.size),
        "test_high_events": int(is_high(y).sum()),
        "fit_high_share": fit_rate,
        "layers": described,
        "rules": {
            rule: {k: row[k] for k in ("alerts", "tp", "fp", "fn")} for rule, row in table.items()
        },
    }
    thresholds = [
        [name, score, kind, level, value]
        for score, row in described.items()
        for kind in ("conformal", "false_alarm_budget")
        for level, value in row[kind].items()
    ]
    pooled = {
        "y": y,
        "alerts": alerts,
        "reviews": reviews,
        "forecasts": forecasts,
        "probability": probability,
        "values": values,
        "fit_rate": np.full(y.size, fit_rate),
    }
    return summary, thresholds, pooled


def ranked_scores(values, probability):
    """Native scores are risks already; the logistic score is pooled on its calibrated scale."""
    return {**{n: values[n] for n in NATIVE}, "logistic": probability["logistic"]}


def build():
    """The report and the artifact tables. Deterministic given the saved arrays."""
    _, base = read_config()
    cfg = {**CONFIG, "cost_threshold": cost_threshold(base), "review_band": review_band(base)}
    rotations, thresholds, runs = {}, [], []
    for name in ROTATIONS:
        summary, rows, pooled = run_summary(name, load_run(name)[0], base)
        rotations[name] = summary
        thresholds += rows
        runs.append(pooled)

    y = np.concatenate([run["y"] for run in runs])
    strata = [run["y"].size for run in runs]

    def join(key):
        return {n: np.concatenate([run[key][n] for run in runs]) for n in runs[0][key]}

    alerts, reviews, forecasts = join("alerts"), join("reviews"), join("forecasts")
    probability, values = join("probability"), join("values")
    fit_rate = np.concatenate([run["fit_rate"] for run in runs])
    sensitivity = CONFIG["sensitivity_value_forecast"]
    table, review = summarise(y, alerts, reviews, forecasts, base, values[sensitivity])
    ranked = ranked_scores(values, probability)
    plain = [n for n in alerts if n not in reviews]
    costs = {n: decision_cost(y, forecasts[n], base) for n in plain}
    contrasts, auc_contrast = bootstrap(
        y, {n: alerts[n] for n in plain}, forecasts, costs, ranked, strata
    )
    rank = ranking(y, ranked)
    for name, row in auc_contrast.items():
        rank[name]["roc_auc_minus_persistence"] = row

    parts = load_run(OFFICIAL_RUN)[0]
    layers, o_alerts, o_reviews, o_prob, o_values, o_forecasts = score_run(parts, "official", base)
    oy = parts["official"]["y"]
    o_table, o_review = summarise(oy, o_alerts, o_reviews, o_forecasts, base, o_values[sensitivity])
    o_fit_rate = float(is_high(fit_rows(parts, CONFIG["fit_parts"])["y"]).mean())
    official = {
        "events": int(oy.size),
        "high_events": int(is_high(oy).sum()),
        "high_share": float(is_high(oy).mean()),
        "fit_high_share": o_fit_rate,
        "layers": describe_layers(layers),
        "rules": o_table,
        "review_rules": o_review,
        "native_forecasts": native_reference(oy, parts["official"], base),
        "ranking": ranking(oy, ranked_scores(o_values, o_prob)),
        "calibration": calibration_check(oy, o_prob, base, np.full(oy.size, o_fit_rate)),
    }
    report = {
        "interpretation": INTERPRETATION,
        "limits": LIMITS,
        "method": method(cfg),
        "commands": COMMANDS,
        "seeds": {"bootstrap": cfg["seed"], "base_fits": "as saved by selector.py, seed 42"},
        "replay_environment": {"OPENBLAS_NUM_THREADS": "1"},
        "config": cfg,
        "decision": decide(contrasts),
        "pooled_id_test": {
            "events": int(y.size),
            "high_events": int(is_high(y).sum()),
            "high_share": float(is_high(y).mean()),
            "native_forecasts": native_reference(y, values, base),
            "rules": table,
            "review_rules": review,
            "ranking": rank,
            "calibration": calibration_check(y, probability, base, fit_rate),
            "contrasts": contrasts,
        },
        "rotations": rotations,
        "official_transfer": official,
        "inputs_sha256": {
            f"{n}.npz": file_digest(ARRAYS / f"{n}.npz") for n in (*ROTATIONS, OFFICIAL_RUN)
        },
    }
    return rounded(report), operating_points(y, ranked, base), thresholds


INTERPRETATION = (
    "Exploratory audit of alert rules for the ESA high-risk class, final reported log10 risk "
    ">= -6. The target is the last reported risk, not a collision outcome. Alert layers are "
    "fitted on held-out parts of each run and scored on the five disjoint event-ID test blocks; "
    "the official set is descriptive transfer."
)
LIMITS = [
    "All local and official labels were examined in earlier rounds, and the base forecasts, "
    "features and splits come from those rounds.",
    "The five test blocks hold few high-risk events, so recall moves in coarse steps and every "
    "interval is wide.",
    "The five fits share training events. Pooled intervals resample test events with the fits "
    "held fixed and do not treat rotations as independent replicates.",
    "The conformal recall guarantee is marginal, assumes that high-risk events in the fit and test "
    "parts are exchangeable, and holds on average over fit sets, not for each block.",
    "The logistic layer is fitted on the selector part and thresholded on the calibration part, "
    "so its thresholds rest on fewer high-risk events than the native scores' thresholds, which "
    "use both parts.",
    "On the seed-42 redraw the selector part is the guard validation set that the base models "
    "already used, so the official layers are not out of sample for the base models. The "
    "official set is reported descriptively, without intervals.",
    "Secondary contrasts are not adjusted for multiple comparisons.",
]
COMMANDS = [
    ".venv/Scripts/python scripts/alert_audit.py",
    ".venv/Scripts/python scripts/alert_audit.py --check",
]


def method(cfg):
    return {
        "alert_target": "final reported risk >= -6",
        "scores": {
            "persistence": "last reported risk before the cutoff",
            "guarded": "shipped decision-hurdle forecast",
            "direct": "direct regression forecast",
            "logistic": (
                f"L2-penalised logistic regression, C = {cfg['logistic']['C']} on standardised "
                + ", ".join(FEATURES)
                + "; fitted on the selector part, then calibrated and thresholded on the "
                "calibration part"
            ),
        },
        "fit_parts": (
            "selector and calibration parts of each run (selector only for the logistic "
            "coefficients). Test and official labels are never read by a fit."
        ),
        "rules": {
            "at_-6": "alert where the forecast itself is at least -6",
            "platt_cost": (
                f"Platt-calibrated probability >= {cfg['cost_threshold']} = c_fp / (c_fn + c_fp)"
            ),
            "isotonic_cost": "isotonic-calibrated probability >= the same threshold",
            "conformal_recall": (
                "score >= k-th smallest high-risk fit score, k = floor((n + 1)(1 - target)); "
                "k = 0 alerts every event"
            ),
            "false_alarm_pct": (
                "lowest fit non-high score at which at most the budget share of fit non-high "
                "events is alerted"
            ),
            "platt_review": (
                f"Bayes rule with review: dismiss at or below {cfg['review_band'][0]}, alert at "
                f"or above {cfg['review_band'][1]}, review in between; decision cost only"
            ),
        },
        "challenge_loss": (
            f"fmts_remedies.exact_esa on a forecast equal to max({cfg['value_forecast']}, -6) "
            "where the rule alerts and -6.001 where it does not, so rules differ only in their "
            "alert sets and persistence_at_-6 is the persistence forecast itself. "
            f"esa_loss_sensitivity_value uses max({cfg['sensitivity_value_forecast']}, -6) "
            "instead; that was the value forecast of the first run, changed after it because the "
            "baseline then differed from the persistence forecast. native_forecasts scores each "
            "shipped forecast as it is."
        ),
        "decision_cost": "20 per missed high-risk event, 1 per false alarm, 0.25 per review",
        "bootstrap": (
            f"{cfg['bootstrap']} paired event resamples, seed {cfg['seed']}, stratified by "
            "rotation (selector.resample), shared by every rule and metric. Percentile "
            "intervals conditional on the fits."
        ),
        "pooled_logistic_ranking": (
            "ROC AUC and average precision for the logistic score use its per-rotation Platt "
            "probability, so the pooled ranking mixes five calibrations."
        ),
        "calibration": (
            "Expected high-risk count (sum of calibrated probabilities) against observed, by "
            "decision band. brier_fit_rate is the Brier score of the fit parts' high-risk share."
        ),
    }


def cell(value):
    """Floats to ten decimals, like the report, written as plain Python numbers."""
    return repr(round(float(value), 10) + 0.0) if isinstance(value, float) else value


def table_text(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([cell(v) for v in row])
    return buffer.getvalue()


def outputs(report, points, thresholds):
    """File name to text, written with LF endings."""
    header = list(points[0])
    return {
        REPORT: render(report) + "\n",
        ARTIFACTS / "operating_points.tsv": table_text(header, [list(p.values()) for p in points]),
        ARTIFACTS / "thresholds.tsv": table_text(
            ["run", "score", "kind", "level", "threshold"], thresholds
        ),
    }
