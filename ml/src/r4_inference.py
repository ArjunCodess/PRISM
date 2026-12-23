"""Round 4 WP6: paired inference, influence and calibration evidence (``docs/R4_INFERENCE.md``).

Everything here reads saved predictions; nothing is fitted. The challenge loss is recomputed
from per-event contributions with arithmetic written separately from ``r4_metrics``, so that
agreement between the two is a check and not an identity. The unit of every resample and every
removal is the event.

A procedure enters as one array per event: ``pieces`` (tp, fp, fn, squared error on a positive,
positive) for the loss, or a ranking score for the review-budget count.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from fractions import Fraction
from itertools import combinations, islice

import numpy as np
import r4_metrics as M

THRESHOLD = -6.0
CLIP = -6.001
TOL = 1e-9
# Largest exhaustive removal search; beyond it only a greedy upper bound is reported.
MAX_EXACT_REMOVALS = {"esa_loss": 3, "high_risk_found": 2}
MAX_COMBINATIONS = 12_000_000


# Loss from event contributions.


def event_pieces(y, forecast) -> np.ndarray:
    """Per event: tp, fp, fn, squared error on a positive, positive."""
    y, forecast = np.asarray(y, dtype=float), np.asarray(forecast, dtype=float)
    if y.ndim != 1 or y.shape != forecast.shape or not y.size:
        raise ValueError("one finite forecast per event is required")
    if not (np.isfinite(y).all() and np.isfinite(forecast).all()):
        raise ValueError("targets and forecasts must be finite")
    value = np.where(forecast < THRESHOLD, CLIP, forecast)
    actual, called = y >= THRESHOLD, value >= THRESHOLD
    out = np.zeros((y.size, 5))
    out[:, 0] = actual & called
    out[:, 1] = ~actual & called
    out[:, 2] = actual & ~called
    out[:, 3] = actual * (y - value) ** 2
    out[:, 4] = actual
    return out


def pieces_loss(sums) -> np.ndarray:
    """(SSE / positives) * (5tp + 4fn + fp) / (5tp): NaN without positives, inf without tp.

    Sums may be weighted (fractional). Counts below ``TOL`` are zero.
    """
    sums = np.asarray(sums, dtype=float)
    tp, fp, fn, sse, positives = (sums[..., i] for i in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = (sse * (5 * tp + 4 * fn + fp)) / (5 * tp * positives)
    loss = np.where(tp > TOL, loss, np.inf)
    return np.where(positives > TOL, loss, np.nan)


def difference(a, b) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.asarray(a, dtype=float) - np.asarray(b, dtype=float)


def loss_delta(a: np.ndarray, b: np.ndarray, weights=None) -> float:
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    return float(difference(pieces_loss(w @ a), pieces_loss(w @ b)))


def loss_summary(pieces: np.ndarray, weights=None) -> dict[str, float]:
    w = np.ones(len(pieces)) if weights is None else np.asarray(weights, dtype=float)
    tp, fp, fn, sse, positives = w @ pieces
    called = tp + fp
    return {
        "esa_loss": float(pieces_loss(w @ pieces)),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "positives": float(positives),
        "mse_high": float(sse / positives) if positives > TOL else math.nan,
        "recall": float(tp / positives) if positives > TOL else math.nan,
        "precision": float(tp / called) if called > TOL else math.nan,
        "f2": float(5 * tp / (5 * tp + 4 * fn + fp)) if 5 * tp + 4 * fn + fp > TOL else 0.0,
    }


# Review budget.


def review_probability(score, fold, budget: float = 0.05) -> np.ndarray:
    """Chance that each event is in its block's review set when ties are broken at random."""
    score, fold = np.asarray(score, dtype=float), np.asarray(fold)
    ratio = Fraction(str(budget))
    out = np.zeros(score.size)
    for f in np.unique(fold):
        where = np.flatnonzero(fold == f)
        block = score[where]
        ordered = np.sort(block)
        above = block.size - np.searchsorted(ordered, block, side="right")
        tied = np.searchsorted(ordered, block, side="right") - np.searchsorted(ordered, block)
        quota = math.ceil(ratio * block.size)
        out[where] = np.clip((quota - above) / tied, 0.0, 1.0)
    return out


def weighted_found(score, positive, fold, weights, budget: float = 0.05) -> dict[str, np.ndarray]:
    """For each weight row (draws x events): positives found, reviewed weight, positives.

    Each block reviews ``ceil(budget x block weight)``; tied events share the last places.
    """
    score, fold = np.asarray(score, dtype=float), np.asarray(fold)
    positive = np.asarray(positive, dtype=float)
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    found = np.zeros(len(weights))
    reviewed = np.zeros(len(weights))
    for f in np.unique(fold):
        where = np.flatnonzero(fold == f)
        order = where[np.argsort(-score[where], kind="stable")]
        ranked = score[order]
        starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
        w = weights[:, order]
        size = np.add.reduceat(w, starts, axis=1)
        hits = np.add.reduceat(w * positive[order], starts, axis=1)
        total = size.sum(axis=1)
        quota = np.ceil(np.round(float(budget) * total, 9))
        before = np.cumsum(size, axis=1) - size
        taken = np.clip(quota[:, None] - before, 0.0, size)
        share = np.divide(taken, size, out=np.zeros_like(size), where=size > 0)
        found += (share * hits).sum(axis=1)
        reviewed += taken.sum(axis=1)
    return {"found": found, "reviewed": reviewed, "positives": weights @ positive}


def found_delta(challenger, comparator, positive, fold, budget=0.05, weights=None) -> float:
    w = np.ones((1, len(positive))) if weights is None else np.atleast_2d(weights)
    a = weighted_found(challenger, positive, fold, w, budget)["found"]
    b = weighted_found(comparator, positive, fold, w, budget)["found"]
    return float(np.round(a[0] - b[0], 9))


# Paired event bootstrap.


def outcome_strata(y, fold) -> np.ndarray:
    codes = np.unique(np.asarray(fold), return_inverse=True)[1].reshape(-1)
    return 2 * codes + (np.asarray(y, dtype=float) >= THRESHOLD)


def resample_counts(strata, draws: int, seed: int, chunk: int = 500) -> Iterator[np.ndarray]:
    """Draw event indices with replacement inside each stratum and count them.

    A second, independent random stream beside ``r4_metrics.event_weights``.
    """
    strata = np.asarray(strata)
    members = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    rng = np.random.default_rng(seed)
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        counts = np.zeros((size, strata.size))
        rows = np.arange(size)[:, None]
        for where in members:
            picks = rng.integers(0, where.size, (size, where.size))
            flat = np.bincount((picks + rows * where.size).ravel(), minlength=size * where.size)
            counts[:, where] = flat.reshape(size, where.size)
        yield counts


def draw_contrasts(a, b, metric: str, weight_chunks, fold=None, positive=None, budget=0.05):
    """Challenger minus comparator for every resample of every weight chunk."""
    values = []
    for weights in weight_chunks:
        if metric == "esa_loss":
            values.append(difference(pieces_loss(weights @ a), pieces_loss(weights @ b)))
        else:
            first = weighted_found(a, positive, fold, weights, budget)["found"]
            second = weighted_found(b, positive, fold, weights, budget)["found"]
            values.append(np.round(first - second, 9))
    return np.concatenate(values)


def draw_summary(estimate: float, values: np.ndarray) -> dict[str, object]:
    """``r4_metrics.summarize_draws`` plus the conditional standard deviation."""
    result = M.summarize_draws(estimate, values)
    finite = values[np.isfinite(values)]
    result["sd_finite_draws"] = float(finite.std()) if finite.size else None
    return result


def paired(
    y, fold, a, b, metric: str, draws: int = 10_000, seed: int = 42, check_seed: int = 4242
) -> dict[str, object]:
    """Contrast of two procedures with the protocol draws and an independent check stream.

    ``a`` and ``b`` are pieces for ``esa_loss`` and ranking scores for ``high_risk_found``.
    """
    y, fold = np.asarray(y, dtype=float), np.asarray(fold)
    positive = (y >= THRESHOLD).astype(float)
    if metric == "esa_loss":
        estimate = loss_delta(a, b)
    elif metric == "high_risk_found":
        estimate = float(
            np.round(
                np.sum((review_probability(a, fold) - review_probability(b, fold)) * positive), 9
            )
        )
    else:
        raise ValueError(f"unknown metric {metric!r}")
    result: dict[str, object] = {"metric": metric, "estimate": estimate}
    streams = {
        "stratified": M.event_weights(M.bootstrap_strata(y, fold, True), draws, seed),
        "unstratified": M.event_weights(M.bootstrap_strata(y, fold, False), draws, seed),
        "independent_stream": resample_counts(outcome_strata(y, fold), draws, check_seed),
    }
    for name, chunks in streams.items():
        values = draw_contrasts(a, b, metric, chunks, fold, positive)
        result[name] = draw_summary(estimate, values)
    return result


# Influence: which events drive a contrast.


def changed_calls(y, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Event positions whose call, or whose squared error on a positive, differs."""
    high = np.asarray(y, dtype=float) >= THRESHOLD
    called_a, called_b = a[:, 0] + a[:, 1] > 0, b[:, 0] + b[:, 1] > 0
    moved = high & (np.abs(a[:, 3] - b[:, 3]) > TOL)
    return {
        "true_positive_gained": np.flatnonzero(high & called_a & ~called_b),
        "true_positive_lost": np.flatnonzero(high & ~called_a & called_b),
        "false_positive_added": np.flatnonzero(~high & called_a & ~called_b),
        "false_positive_removed": np.flatnonzero(~high & ~called_a & called_b),
        "positives_with_changed_error": np.flatnonzero(moved),
    }


def _combination_chunks(n: int, k: int, chunk: int = 500_000) -> Iterator[np.ndarray]:
    iterator = combinations(range(n), k)
    while True:
        block = np.fromiter(
            (i for combo in islice(iterator, chunk) for i in combo), dtype=np.int64
        ).reshape(-1, k)
        if not len(block):
            return
        yield block


def _reversed(values: np.ndarray, sign: float) -> np.ndarray:
    """True where an estimate of sign ``sign`` is no longer on that side. NaN never counts."""
    return values * sign <= TOL


def leave_one_out_loss(a: np.ndarray, b: np.ndarray, positions) -> np.ndarray:
    positions = np.asarray(positions)
    return difference(pieces_loss(a.sum(0) - a[positions]), pieces_loss(b.sum(0) - b[positions]))


def leave_one_out_found(a, b, positive, fold, positions, budget=0.05) -> np.ndarray:
    positions = np.asarray(positions)
    values = []
    for start in range(0, positions.size, 200):
        part = positions[start : start + 200]
        weights = np.ones((part.size, len(positive)))
        weights[np.arange(part.size), part] = 0
        first = weighted_found(a, positive, fold, weights, budget)["found"]
        second = weighted_found(b, positive, fold, weights, budget)["found"]
        values.append(np.round(first - second, 9))
    return np.concatenate(values) if values else np.array([])


def _exact_loss(a, b, candidates, sign, k) -> np.ndarray | None:
    pa, pb = a[candidates], b[candidates]
    total_a, total_b = a.sum(0), b.sum(0)
    for block in _combination_chunks(candidates.size, k):
        values = difference(
            pieces_loss(total_a - pa[block].sum(1)), pieces_loss(total_b - pb[block].sum(1))
        )
        hit = np.flatnonzero(_reversed(values, sign))
        if hit.size:
            return candidates[block[hit[0]]]
    return None


def _exact_found(a, b, positive, fold, candidates, sign, k, budget) -> np.ndarray | None:
    for block in _combination_chunks(candidates.size, k, chunk=200):
        removed = candidates[block]
        weights = np.ones((len(removed), len(positive)))
        np.put_along_axis(weights, removed, 0.0, axis=1)
        values = np.round(
            weighted_found(a, positive, fold, weights, budget)["found"]
            - weighted_found(b, positive, fold, weights, budget)["found"],
            9,
        )
        hit = np.flatnonzero(_reversed(values, sign))
        if hit.size:
            return removed[hit[0]]
    return None


def minimum_removals(
    a, b, metric: str, candidates, fold=None, positive=None, budget=0.05, max_exact=None
) -> dict[str, object]:
    """Fewest removed events after which the estimate no longer has its sign.

    Exhaustive up to ``max_exact`` removals, then a greedy search whose result is only an upper
    bound. ``candidates`` are the event positions that may be removed.
    """
    candidates = np.asarray(candidates, dtype=np.int64)
    max_exact = MAX_EXACT_REMOVALS[metric] if max_exact is None else max_exact
    if metric == "esa_loss":
        estimate = loss_delta(a, b)
    else:
        estimate = found_delta(a, b, positive, fold, budget)
    base = {"estimate": estimate, "candidates": int(candidates.size)}
    if not np.isfinite(estimate) or abs(estimate) <= TOL:
        return {**base, "status": "no_sign_to_reverse", "removals": None, "removed": []}
    sign = math.copysign(1.0, estimate)
    searched = 0
    for k in range(1, max_exact + 1):
        if k > candidates.size or math.comb(candidates.size, k) > MAX_COMBINATIONS:
            break
        if metric == "esa_loss":
            found = _exact_loss(a, b, candidates, sign, k)
        else:
            found = _exact_found(a, b, positive, fold, candidates, sign, k, budget)
        searched = k
        if found is not None:
            return {
                **base,
                "status": "exact_minimum",
                "removals": k,
                "exhaustive_up_to": k,
                "removed": sorted(int(i) for i in found),
            }

    weights = np.ones(len(a))
    remaining, removed = candidates.copy(), []
    while remaining.size:
        if metric == "esa_loss":
            values = difference(
                pieces_loss(weights @ a - a[remaining]), pieces_loss(weights @ b - b[remaining])
            )
        else:
            trials = []
            for start in range(0, remaining.size, 200):
                part = remaining[start : start + 200]
                w = np.tile(weights, (part.size, 1))
                w[np.arange(part.size), part] = 0
                trials.append(
                    weighted_found(a, positive, fold, w, budget)["found"]
                    - weighted_found(b, positive, fold, w, budget)["found"]
                )
            values = np.round(np.concatenate(trials), 9)
        score = np.where(np.isnan(values), np.inf, values * sign)
        best = int(np.argmin(score))
        removed.append(int(remaining[best]))
        weights[remaining[best]] = 0
        remaining = np.delete(remaining, best)
        if _reversed(np.asarray(values[best]), sign):
            return {
                **base,
                "status": "greedy_upper_bound",
                "removals": len(removed),
                "exhaustive_up_to": searched,
                "removed": sorted(removed),
            }
    return {
        **base,
        "status": "not_reversed",
        "removals": None,
        "exhaustive_up_to": searched,
        "removed": [],
    }


# Partition (fitting) variation.


def partition_variation(repeat_sums: np.ndarray, procedures, comparator="persistence") -> dict:
    """Spread of the pooled loss contrast over repeated outer partitions.

    ``repeat_sums`` is partitions x procedures x folds x pieces. Each partition predicts every
    event once; partitions are summarised side by side and never pooled as extra events.
    """
    pooled = pieces_loss(np.asarray(repeat_sums, dtype=float).sum(axis=2))
    base = pooled[:, list(procedures).index(comparator)]
    result = {}
    for i, name in enumerate(procedures):
        if name == comparator:
            continue
        delta = difference(pooled[:, i], base)
        finite = delta[np.isfinite(delta)]
        result[str(name)] = {
            "partitions": int(delta.size),
            "finite": int(finite.size),
            "mean_delta": float(finite.mean()),
            "sd_delta": float(finite.std(ddof=1)),
            "min_delta": float(finite.min()),
            "median_delta": float(np.median(finite)),
            "max_delta": float(finite.max()),
            "favourable": int((delta < -TOL).sum()),
            "unfavourable": int((delta > TOL).sum()),
            "loss_by_partition": [float(v) for v in pooled[:, i]],
        }
    return result


# Calibration evidence.


def probability_calibration(y, probability, groups: int = 10) -> dict[str, object]:
    """Empirical calibration of pooled out-of-fold probabilities. It guarantees nothing."""
    high = (np.asarray(y, dtype=float) >= THRESHOLD).astype(float)
    p = np.asarray(probability, dtype=float)
    if not ((p >= 0).all() and (p <= 1).all()):
        raise ValueError("not probabilities")
    brier = float(np.mean((p - high) ** 2))
    reference = float(high.mean() * (1 - high.mean()))
    edges = np.unique(np.quantile(p, np.linspace(0, 1, groups + 1), method="inverted_cdf"))
    bins = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, max(edges.size - 2, 0))
    table = [
        {
            "n": int((bins == b).sum()),
            "mean_probability": float(p[bins == b].mean()),
            "observed_share": float(high[bins == b].mean()),
            "positives": int(high[bins == b].sum()),
        }
        for b in np.unique(bins)
    ]
    return {
        "events": int(p.size),
        "positives": int(high.sum()),
        "expected_positives": float(p.sum()),
        "brier": brier,
        "brier_skill_vs_observed_share": 1 - brier / reference if reference else None,
        "quantile_bins": table,
    }
