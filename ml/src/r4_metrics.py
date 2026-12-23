"""Round 4 scoring: the one place where forecasts meet labels (``docs/R4_PROTOCOL.md``).

Challenge loss is MSE over the truly high events divided by F2, on forecasts clipped as the
challenge did. Without a positive it is NaN (undefined). With positives but no true positive
it is infinite. This matches ``rt3_analyses.loss_from_sums`` and deliberately differs from
the legacy ``evaluate.esa_loss``, which returns a large finite value or zero in those cases.

Pooling adds the sufficient statistics of all outer predictions before the loss is computed.
The mean of the fold losses is only a secondary diagnostic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction

import numpy as np

HIGH_RISK_THRESHOLD = -6.0
CLIP_VALUE = -6.001
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
# Part of the random stream: changing it changes the draws.
CHUNK = 500
REVIEW_BUDGET = 0.05


def _vector(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty vector")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _vectors(**named) -> list[np.ndarray]:
    arrays = [_vector(values, name) for name, values in named.items()]
    if len({array.size for array in arrays}) != 1:
        raise ValueError(f"lengths differ: {', '.join(named)}")
    return arrays


def is_high(values) -> np.ndarray:
    return np.asarray(values, dtype=float) >= HIGH_RISK_THRESHOLD


def clip_challenge(forecast) -> np.ndarray:
    """Forecasts below -6 become -6.001; -6 and above are unchanged."""
    forecast = np.asarray(forecast, dtype=float)
    return np.where(forecast < HIGH_RISK_THRESHOLD, CLIP_VALUE, forecast)


def loss_pieces(y, forecast) -> np.ndarray:
    """Per event: tp, fp, fn, squared error on positives, positive. Sums of rows pool."""
    y, forecast = _vectors(y=y, forecast=forecast)
    clipped = clip_challenge(forecast)
    actual, called = is_high(y), is_high(clipped)
    return np.column_stack(
        [
            actual & called,
            ~actual & called,
            actual & ~called,
            np.where(actual, (y - clipped) ** 2, 0.0),
            actual,
        ]
    ).astype(float)


def loss_from_sums(sums) -> np.ndarray:
    """Challenge loss from summed pieces. NaN without positives, infinite if F2 = 0."""
    tp, fp, fn, sse, positives = np.moveaxis(np.asarray(sums, dtype=float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = 5 * tp + 4 * fn + fp
        f2 = np.where(denominator > 0, 5 * tp / np.where(denominator > 0, denominator, 1), 0.0)
        loss = np.where(f2 > 0, (sse / positives) / np.where(f2 > 0, f2, 1), np.inf)
    return np.where(positives > 0, loss, np.nan)


def esa_loss(y, forecast) -> float:
    return float(loss_from_sums(loss_pieces(y, forecast).sum(axis=0)))


def pooled_summary(y, forecast, fold) -> dict[str, object]:
    """Loss on the pooled sufficient statistics, with its parts and the fold diagnostic."""
    y, forecast = _vectors(y=y, forecast=forecast)
    fold = np.asarray(fold)
    if fold.shape != y.shape:
        raise ValueError("one fold per event is required")
    pieces = loss_pieces(y, forecast)
    tp, fp, fn, sse, positives = pieces.sum(axis=0)
    fold_losses = {
        int(f): float(loss_from_sums(pieces[fold == f].sum(axis=0))) for f in np.unique(fold)
    }
    return {
        "n": int(y.size),
        "positives": int(positives),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "recall": float(tp / positives) if positives else math.nan,
        "precision": float(tp / (tp + fp)) if tp + fp else math.nan,
        "f2": float(5 * tp / (5 * tp + 4 * fn + fp)) if 5 * tp + 4 * fn + fp else 0.0,
        "mse_hr": float(sse / positives) if positives else math.nan,
        "esa_loss": float(loss_from_sums(pieces.sum(axis=0))),
        "fold_losses": fold_losses,
        "mean_fold_loss": float(np.mean(list(fold_losses.values()))),
    }


# Review budget.


def review_count(n, budget: float = REVIEW_BUDGET):
    """ceil(budget x n) in integer arithmetic, so that 0.05 x 1660 is 83 and not 84."""
    ratio = Fraction(str(budget))
    if not 0 < ratio <= 1:
        raise ValueError("budget must lie in (0, 1]")
    return -(-np.asarray(n, dtype=np.int64) * ratio.numerator // ratio.denominator)


def _tie_groups(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order by falling score and the start of every run of equal scores in that order."""
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    return order, np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])


def _found(score, positive, fold, weights, budget) -> np.ndarray:
    """High events in the reviewed set, per weight row and per fold (rows x folds)."""
    folds = np.unique(fold)
    result = np.zeros((weights.shape[0], folds.size))
    for column, f in enumerate(folds):
        where = np.flatnonzero(fold == f)
        order, starts = _tie_groups(score[where])
        ranked = weights[:, where[order]]
        size = np.add.reduceat(ranked, starts, axis=1)
        hits = np.add.reduceat(ranked * positive[where[order]], starts, axis=1)
        quota = review_count(np.rint(size.sum(axis=1)).astype(np.int64), budget)
        taken = np.clip(quota[:, None] - (np.cumsum(size, axis=1) - size), 0, size)
        share = np.divide(taken, size, out=np.zeros_like(size), where=size > 0)
        result[:, column] = (share * hits).sum(axis=1)
    return result


def review_found(y, score, fold, budget: float = REVIEW_BUDGET) -> dict[str, object]:
    """Review the top share of each outer block by score and count the high events found.

    Events tied at the cut are counted in expectation over a random order, so the count can be
    fractional and never depends on event order.
    """
    y, score = _vectors(y=y, score=score)
    fold = np.asarray(fold)
    if fold.shape != y.shape:
        raise ValueError("one fold per event is required")
    folds = np.unique(fold)
    found = _found(score, is_high(y).astype(float), fold, np.ones((1, y.size)), budget)[0]
    reviewed = {int(f): int(review_count((fold == f).sum(), budget)) for f in folds}
    return {
        "budget": budget,
        "found": float(found.sum()),
        "positives": int(is_high(y).sum()),
        "reviewed": int(sum(reviewed.values())),
        "by_fold": {int(f): float(value) for f, value in zip(folds, found, strict=True)},
        "reviewed_by_fold": reviewed,
    }


# Paired event bootstrap.


def event_weights(
    strata, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> Iterator[np.ndarray]:
    """Chunks of (draws x events) multiplicities, resampled inside each stratum."""
    strata = np.asarray(strata)
    members = [np.flatnonzero(strata == value) for value in np.unique(strata, axis=0)]
    rng = np.random.default_rng(seed)
    for start in range(0, draws, CHUNK):
        size = min(CHUNK, draws - start)
        weights = np.zeros((size, strata.size))
        for where in members:
            n = where.size
            weights[:, where] = rng.multinomial(n, np.full(n, 1 / n), size=size)
        yield weights


def bootstrap_strata(y, fold, stratified: bool = True) -> np.ndarray:
    """Primary strata are outer block by outcome. The sensitivity analysis uses one stratum."""
    y, fold = np.asarray(y, dtype=float), np.asarray(fold, dtype=np.int64)
    if not stratified:
        return np.zeros(y.size, dtype=np.int64)
    codes = np.unique(fold, return_inverse=True)[1]
    return 2 * codes.reshape(y.shape) + is_high(y)


def _order_statistic(ordered: np.ndarray, q: float) -> float:
    """Inverted-CDF quantile without interpolation, so infinite draws cannot turn into NaN."""
    return float(ordered[max(math.ceil(q * ordered.size - 1e-9) - 1, 0)])


def summarize_draws(estimate: float, values, level: float = 0.95) -> dict[str, object]:
    """Percentile interval and two-sided sign p-value, with odd draws counted separately.

    A draw is undefined if the contrast is NaN (no positives, or both losses infinite) and
    infinite if it is +/-inf. Infinite draws stay in the interval as extreme values. Undefined
    draws leave the interval and count against both signs in the p-value.
    """
    values = np.asarray(values, dtype=float)
    undefined = np.isnan(values)
    defined = np.sort(values[~undefined])
    tail = (1 - level) / 2
    not_below = int((defined >= 0).sum() + undefined.sum())
    not_above = int((defined <= 0).sum() + undefined.sum())
    return {
        "estimate": float(estimate),
        "ci": [_order_statistic(defined, q) for q in (tail, 1 - tail)] if defined.size else None,
        "level": level,
        "p_value": min(1.0, 2 * (1 + min(not_below, not_above)) / (1 + values.size)),
        "draws": int(values.size),
        "finite_draws": int(np.isfinite(values).sum()),
        "undefined_draws": int(undefined.sum()),
        "positive_infinite_draws": int(np.sum(values == np.inf)),
        "negative_infinite_draws": int(np.sum(values == -np.inf)),
    }


def compare_loss(
    y,
    challenger,
    comparator,
    fold,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Challenger minus comparator pooled challenge loss. Negative favours the challenger."""
    y, challenger, comparator = _vectors(y=y, challenger=challenger, comparator=comparator)
    first, second = loss_pieces(y, challenger), loss_pieces(y, comparator)
    estimate = loss_from_sums(first.sum(0)) - loss_from_sums(second.sum(0))
    result: dict[str, object] = {"metric": "esa_loss", "estimate": float(estimate)}
    for name, stratified in (("stratified", True), ("unstratified", False)):
        a_parts, b_parts = [], []
        for weights in event_weights(bootstrap_strata(y, fold, stratified), draws, seed):
            a_parts.append(loss_from_sums(weights @ first))
            b_parts.append(loss_from_sums(weights @ second))
        a, b = np.concatenate(a_parts), np.concatenate(b_parts)
        with np.errstate(invalid="ignore"):
            difference = a - b
        result[name] = {
            **summarize_draws(estimate, difference),
            "challenger_infinite_draws": int(np.isinf(a).sum()),
            "comparator_infinite_draws": int(np.isinf(b).sum()),
        }
    return result


def compare_found(
    y,
    challenger,
    comparator,
    fold,
    budget: float = REVIEW_BUDGET,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Challenger minus comparator high events found at the same review workload.

    The arguments are ranking scores. Every draw ranks its resampled block again.
    """
    y, challenger, comparator = _vectors(y=y, challenger=challenger, comparator=comparator)
    fold = np.asarray(fold)
    positive = is_high(y).astype(float)
    estimate = (
        review_found(y, challenger, fold, budget)["found"]
        - review_found(y, comparator, fold, budget)["found"]
    )
    result: dict[str, object] = {"metric": "high_risk_found", "estimate": float(estimate)}
    for name, stratified in (("stratified", True), ("unstratified", False)):
        values = []
        for weights in event_weights(bootstrap_strata(y, fold, stratified), draws, seed):
            a = _found(challenger, positive, fold, weights, budget).sum(axis=1)
            b = _found(comparator, positive, fold, weights, budget).sum(axis=1)
            values.append(a - b)
        # Sums of fractions from tied events can leave rounding noise around a true tie.
        result[name] = summarize_draws(estimate, np.round(np.concatenate(values), 9))
    return result


def holm(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, object]]:
    """Holm step-down adjusted p-values for one family."""
    values = {name: float(p) for name, p in p_values.items()}
    if any(not 0 <= p <= 1 for p in values.values()):
        raise ValueError("p-values must lie in [0, 1]")
    running, result = 0.0, {}
    for rank, name in enumerate(sorted(values, key=lambda n: (values[n], n))):
        running = max(running, min(1.0, (len(values) - rank) * values[name]))
        result[name] = {"p": values[name], "p_holm": running, "reject": running <= alpha}
    return {name: result[name] for name in values}


# Records. Duck typed: anything with the PredictionRecord attributes of ``r4_protocol``.


def align_records(records: Iterable, labels, procedure: str) -> dict[str, np.ndarray]:
    """Arrays in label order for one procedure: exactly one prediction for every labelled event."""
    chosen = [record for record in records if record.procedure == procedure]
    if not chosen:
        raise ValueError(f"no records for procedure {procedure!r}")
    for field in ("population", "horizon", "partition"):
        if len({getattr(record, field) for record in chosen}) != 1:
            raise ValueError(f"{procedure}: records mix more than one {field}")
    if chosen[0].population != labels.population:
        raise ValueError(f"{procedure}: records and labels come from different populations")
    by_event = {record.event_id: record for record in chosen}
    if len(by_event) != len(chosen):
        raise ValueError(f"{procedure}: more than one prediction for an event")
    ids = labels.event_id.tolist()
    if set(by_event) != set(ids):
        missing, extra = len(set(ids) - set(by_event)), len(set(by_event) - set(ids))
        raise ValueError(f"{procedure}: {missing} events lack a prediction, {extra} are unknown")
    ordered = [by_event[event_id] for event_id in ids]
    return {
        "event_id": labels.event_id,
        "y": labels.final_risk,
        "raw": np.array([r.raw_forecast for r in ordered], dtype=float),
        "challenge": np.array([r.challenge_forecast for r in ordered], dtype=float),
        "ranking": np.array([r.ranking_score for r in ordered], dtype=float),
        "fold": np.array([r.outer_fold for r in ordered], dtype=np.int64),
    }


def score_records(
    records: Sequence, labels, budget: float = REVIEW_BUDGET
) -> dict[str, dict[str, object]]:
    """The common scorer: one summary per procedure, on identical events and folds."""
    result, folds = {}, {}
    for procedure in sorted({record.procedure for record in records}):
        arrays = align_records(records, labels, procedure)
        folds[procedure] = arrays["fold"]
        result[procedure] = {
            **pooled_summary(arrays["y"], arrays["challenge"], arrays["fold"]),
            "mae": float(np.mean(np.abs(arrays["y"] - arrays["raw"]))),
            "review": review_found(arrays["y"], arrays["ranking"], arrays["fold"], budget),
        }
    if len({value.tobytes() for value in folds.values()}) > 1:
        raise ValueError("procedures were not evaluated on the same outer folds")
    return result


def compare_records(
    records: Sequence,
    labels,
    challenger: str,
    comparator: str,
    metric: str = "esa_loss",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    budget: float = REVIEW_BUDGET,
) -> dict[str, object]:
    """Paired contrast of two procedures. ``metric`` is ``esa_loss`` or ``high_risk_found``."""
    a, b = (align_records(records, labels, name) for name in (challenger, comparator))
    if not np.array_equal(a["fold"], b["fold"]):
        raise ValueError("procedures were not evaluated on the same outer folds")
    if metric == "esa_loss":
        result = compare_loss(a["y"], a["challenge"], b["challenge"], a["fold"], draws, seed)
    elif metric == "high_risk_found":
        result = compare_found(a["y"], a["ranking"], b["ranking"], a["fold"], budget, draws, seed)
    else:
        raise ValueError(f"unknown metric {metric!r}")
    return {"challenger": challenger, "comparator": comparator, **result}


def json_safe(value):
    """Replace non-finite floats with the strings ``inf``, ``-inf`` and ``nan``."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(float(value))
    return value
