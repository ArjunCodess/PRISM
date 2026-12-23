"""Round 4 WP6: development-to-official transport and prevalence scenarios.

Transport: a cross-fitted classifier tries to tell development from official histories using
pre-cutoff predictors only. No label, event ID or mission ID enters. Its scores give overlap
diagnostics and importance weights for a sensitivity analysis. Weighting corrects, at most,
differences in the predictors that the classifier captures; it cannot test whether the outcome
given the predictors is the same in both populations.

Prevalence: a scenario analysis that reweights the two outcome classes and leaves the
behaviour within each class as observed. It is not a forecast of any real population.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import r4_data
import r4_inference as I
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

# Never model inputs: identifiers, labels and anything recorded after the cutoff.
EXCLUDED = ("event_id", "mission_id", "c_object_type", "y", "true_risk", "target_time_to_tca")
FOLDS = 5
SEED = 42
MODELS = ("logistic", "hist_gradient_boosting")
PRIMARY_MODEL = "logistic"
# Frozen weighting sensitivity: truncation of the density ratio before normalising.
WEIGHT_CAPS = (10.0, 20.0, 50.0, None)
PRIMARY_CAP = 20.0
# Frozen positive prevalences of the scenario analysis (development 0.0080, official 0.0692).
PREVALENCES = (0.002, 0.004, 0.008, 0.012, 0.02, 0.035, 0.05, 0.07, 0.1)


def predictor_table(histories) -> pd.DataFrame:
    """Pre-cutoff predictors of each history, without identifiers."""
    frame = r4_data.feature_table(histories)
    frame = frame.drop(columns=[c for c in EXCLUDED if c in frame.columns])
    return frame.astype(float)


def standardized_differences(source: pd.DataFrame, target: pd.DataFrame) -> list[dict]:
    """Per predictor: (target mean - source mean) / pooled SD, on values and on pooled ranks."""
    if list(source.columns) != list(target.columns):
        raise ValueError("the two tables must hold the same predictors")

    def smd(a: np.ndarray, b: np.ndarray) -> float:
        if not a.size or not b.size:
            return 0.0
        pooled = np.sqrt((a.var() + b.var()) / 2)
        gap = b.mean() - a.mean()
        return float(gap / pooled) if pooled > 0 else 0.0

    rows = []
    for name in source.columns:
        a, b = source[name].to_numpy(dtype=float), target[name].to_numpy(dtype=float)
        ok_a, ok_b = np.isfinite(a), np.isfinite(b)
        ranks = pd.Series(np.r_[a[ok_a], b[ok_b]]).rank().to_numpy()
        rows.append(
            {
                "predictor": str(name),
                "smd": smd(a[ok_a], b[ok_b]),
                "rank_smd": smd(ranks[: ok_a.sum()], ranks[ok_a.sum() :]),
                "source_missing": float(1 - ok_a.mean()),
                "target_missing": float(1 - ok_b.mean()),
                "source_median": float(np.median(a[ok_a])) if ok_a.any() else None,
                "target_median": float(np.median(b[ok_b])) if ok_b.any() else None,
            }
        )
    return rows


def _design(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed log, median imputation, standardisation and missing flags, fitted on ``train``."""

    def squash(x):
        return np.sign(x) * np.log1p(np.abs(x))

    a, b = squash(train), squash(other)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(a, axis=0))
    missing = np.isnan(a).any(axis=0)
    flags_a, flags_b = np.isnan(a[:, missing]), np.isnan(b[:, missing])
    a = np.where(np.isnan(a), median, a)
    b = np.where(np.isnan(b), median, b)
    mean, sd = a.mean(axis=0), a.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (
        np.column_stack([np.clip((a - mean) / sd, -10, 10), flags_a]),
        np.column_stack([np.clip((b - mean) / sd, -10, 10), flags_b]),
    )


def domain_folds(domain: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Seeded folds, stratified by domain, one fold per event."""
    rng = np.random.default_rng(seed)
    folds = np.empty(domain.size, dtype=np.int64)
    for value in np.unique(domain):
        where = rng.permutation(np.flatnonzero(domain == value))
        folds[where] = np.arange(where.size) % FOLDS
    return folds


def cross_fitted_domain_scores(source: np.ndarray, target: np.ndarray, model: str) -> np.ndarray:
    """P(event is from the target population), each from a fit that never saw the event.

    Returned in source-then-target order. One thread: the sums then run in a fixed order, and
    OpenMP does not stall when other jobs share the machine.
    """
    with threadpool_limits(limits=1):
        x = np.vstack([source, target]).astype(float)
        domain = np.r_[np.zeros(len(source), int), np.ones(len(target), int)]
        folds = domain_folds(domain)
        out = np.empty(domain.size)
        for f in range(FOLDS):
            train, test = folds != f, folds == f
            if model == "logistic":
                a, b = _design(x[train], x[test])
                fitted = LogisticRegression(C=0.1, max_iter=5000, tol=1e-6).fit(a, domain[train])
            elif model == "hist_gradient_boosting":
                a, b = x[train], x[test]
                fitted = HistGradientBoostingClassifier(
                    max_depth=3,
                    learning_rate=0.05,
                    max_iter=200,
                    min_samples_leaf=50,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=SEED,
                ).fit(a, domain[train])
            else:
                raise ValueError(f"unknown domain model {model!r}")
            out[test] = fitted.predict_proba(b)[:, 1]
    return out


def auc(source_scores, target_scores) -> float:
    ranks = pd.Series(np.r_[source_scores, target_scores]).rank().to_numpy()
    n, m = len(source_scores), len(target_scores)
    return float((ranks[n:].sum() - m * (m + 1) / 2) / (n * m))


def overlap(source_scores, target_scores, draws: int = 2000, seed: int = SEED) -> dict:
    """Separation of the two domains and how much common support they share."""
    a, b = np.asarray(source_scores, float), np.asarray(target_scores, float)
    rng = np.random.default_rng(seed)
    order_a = np.sort(a)
    values = []
    for _ in range(draws):
        pa = np.sort(a[rng.integers(0, a.size, a.size)])
        pb = b[rng.integers(0, b.size, b.size)]
        below = np.searchsorted(pa, pb, side="left")
        upto = np.searchsorted(pa, pb, side="right")
        values.append((below + upto).mean() / (2 * a.size))
    low, high = max(a.min(), b.min()), min(a.max(), b.max())
    edges = np.linspace(0, 1, 11)
    return {
        "auc": auc(a, b),
        "auc_ci": [float(np.quantile(values, q)) for q in (0.025, 0.975)],
        "source_share_in_common_range": float(((a >= low) & (a <= high)).mean()),
        "target_share_in_common_range": float(((b >= low) & (b <= high)).mean()),
        "source_share_below_0.05": float((a < 0.05).mean()),
        "target_share_above_0.95": float((b > 0.95).mean()),
        "target_share_above_source_99th": float((b > np.quantile(order_a, 0.99)).mean()),
        "histogram_edges": edges.tolist(),
        "source_histogram": np.histogram(a, edges)[0].tolist(),
        "target_histogram": np.histogram(b, edges)[0].tolist(),
    }


def importance_weights(scores, n_source: int, n_target: int, cap: float | None) -> np.ndarray:
    """Target-to-source density ratio at source events, truncated at ``cap``, mean one."""
    p = np.clip(np.asarray(scores, float), 1e-6, 1 - 1e-6)
    ratio = p / (1 - p) * n_source / n_target
    if cap is not None:
        ratio = np.minimum(ratio, cap)
    return ratio / ratio.mean()


def effective_size(weights) -> float:
    w = np.asarray(weights, float)
    total = w.sum()
    return float(total**2 / np.sum(w**2)) if total > 0 else 0.0


def weighted_recall_difference(y, fold, a, b, weights) -> np.ndarray:
    """Difference in recall at the review budget, one value per row of event weights."""
    positive = (np.asarray(y, float) >= I.THRESHOLD).astype(float)
    first = I.weighted_found(a, positive, fold, weights)
    second = I.weighted_found(b, positive, fold, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.round((first["found"] - second["found"]) / first["positives"], 12)


def weighted_estimate(y, fold, a, b, metric: str, weights) -> float:
    """Pooled loss difference, or recall difference for ``high_risk_found``.

    Recall, not a count, because reweighting changes the number of positives.
    """
    if metric == "esa_loss":
        return I.loss_delta(a, b, weights)
    return float(weighted_recall_difference(y, fold, a, b, np.atleast_2d(weights))[0])


def weighted_contrast(
    y, fold, a, b, metric: str, weights, draws: int = 10_000, seed: int = 42
) -> dict[str, object]:
    """``weighted_estimate`` with an event bootstrap; the weights are held fixed."""
    y, fold = np.asarray(y, float), np.asarray(fold)
    weights = np.asarray(weights, float)
    estimate = weighted_estimate(y, fold, a, b, metric, weights)
    values = []
    for counts in I.resample_counts(I.outcome_strata(y, fold), draws, seed):
        chunk = counts * weights
        if metric == "esa_loss":
            values.append(I.draw_contrasts(a, b, metric, [chunk]))
        else:
            values.append(weighted_recall_difference(y, fold, a, b, chunk))
    return I.draw_summary(estimate, np.concatenate(values))


def binomial_share(k: int, n: int) -> dict[str, object]:
    """Count, share and Clopper-Pearson 95% interval."""
    interval = None
    if n:
        interval = [
            float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
        ]
    return {"count": int(k), "of": int(n), "share": k / n if n else None, "ci95": interval}


def outcome_and_latest(latest, final) -> dict[str, dict[str, object]]:
    """How the outcome and the latest risk relate, in both directions.

    Covariate shift keeps P(outcome | predictors); label shift keeps P(predictors | outcome).
    Each block is a one-predictor view of one of the two assumptions.
    """
    called = np.asarray(latest, float) >= I.THRESHOLD
    high = np.asarray(final, float) >= I.THRESHOLD

    def share(event, given):
        return binomial_share(int(event[given].sum()), int(given.sum()))

    return {
        "ended_high": share(high, np.ones(high.size, bool)),
        "ended_high_given_latest_high": share(high, called),
        "ended_high_given_latest_low": share(high, ~called),
        "latest_high_given_ended_high": share(called, high),
        "latest_high_given_ended_low": share(called, ~high),
    }


# Prevalence scenarios.


def prevalence_weights(y, prevalence: float) -> np.ndarray:
    """Class weights giving the positives this share of the total weight (total kept).

    Within a class every event keeps the same weight, so within-class behaviour is unchanged.
    """
    high = np.asarray(y, float) >= I.THRESHOLD
    observed = high.mean()
    if not 0 < observed < 1 or not 0 < prevalence < 1:
        raise ValueError("both classes and a prevalence inside (0, 1) are required")
    return np.where(high, prevalence / observed, (1 - prevalence) / (1 - observed))


def scenario_loss(y, pieces, prevalence: float) -> dict[str, float]:
    return I.loss_summary(pieces, prevalence_weights(y, prevalence))


def scenario_review(y, score, fold, prevalence: float, budget: float = 0.05) -> dict[str, float]:
    """Recall and precision of the reviewed set at the same share of each block reviewed."""
    positive = (np.asarray(y, float) >= I.THRESHOLD).astype(float)
    out = I.weighted_found(score, positive, fold, prevalence_weights(y, prevalence), budget)
    found, reviewed, positives = (float(out[k][0]) for k in ("found", "reviewed", "positives"))
    return {
        "recall": found / positives,
        "precision": found / reviewed,
        "found_per_1000_events": 1000 * found / len(positive),
        "reviewed": reviewed,
    }
