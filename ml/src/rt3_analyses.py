"""Red-team round 3 analyses on the ESA archive (exploratory, post hoc).

Answers the points of ``docs/RED_TEAM_R3.md`` that existing data and CPU compute can address.
Every analysis here reuses labels that were examined in earlier rounds, so none is confirmatory.

Pre-specification. The design below, including the smallest effects of interest, was written
into this docstring on 22 December 2026 before any number of this module had been computed.
The file history is the only record of that order; it is not an independent registration.

Units of replication. A *refit* is one call of ``selector.fit_run`` (the frozen round 1 systems)
for one XGBoost seed and one event-ID rotation. Seeds are the 20 of ``fit_sensitivity``
(42-51, 1042-1051); rotations are the 5 of ``selector_config.json`` (20 ID blocks, 4 test
blocks per rotation, so the 5 test sets partition the 8,293 eligible events). The official
events (2,167) are never in training; every refit predicts them.

1. Error by risk band. Bands of the final (true) risk y: floor (y = -30), (-30, -10],
   (-10, -6) and [-6, 0]. The challenge's high-risk class is y >= -6, so -6 belongs to the
   top band. MAE and bias (forecast minus y) of the guarded policy and persistence, per band,
   on the official events and on the pooled ID test blocks. Intervals: event bootstrap with the
   seed-42 fits held fixed, and the nested interval of point 2.
2. Nested uncertainty. Contrast guarded minus persistence for challenge loss and MAE.
   Official: the estimand is the mean over the 20 x 5 refit grid; a draw resamples seeds,
   rotations and official events. Pooled ID: per seed, the metric pooled over the 5 disjoint
   test blocks (each scored by its own rotation's model); the estimand is the mean over seeds; a
   draw resamples seeds, test blocks (as clusters) and events within blocks. Also reported:
   fits-only and events-only intervals, and the share of refits better, tied or worse.
3. Decision-metric selector. A selector that may add or drop high calls. Its candidates are,
   simplest first: guarded, persistence, safeguarded direct, direct; blends of direct and
   persistence (weights 0.25, 0.5, 0.75, no safeguard); call-adding rules (guarded, but a
   persistence report in [c, -6) is raised to -6, c in -6.25, -6.5, -7, -7.5, -8); call-
   dropping rules (guarded, but a persistence report >= -6 with calibrated atom probability
   >= q is lowered to -6.001, q in 0.5, 0.7, 0.9, 0.95); and direct-adding (guarded, but
   direct >= -6 replaces a guarded forecast below -6). It is fitted on each refit's selector
   rows only, by challenge loss then MAE, the first candidate winning ties. Primary contrast:
   selector minus guarded, challenge loss, pooled ID test blocks, nested interval over seeds,
   blocks and events. Smallest effect of interest: 0.05 challenge-loss units (about a third of
   the 0.138 gap between the published persistence score 0.694 and the winning 0.556). With
   the 90% nested interval (L90, U90) and the 95% interval (L95, U95):
   superior if U95 < 0; non-inferior if U90 < +0.05; equivalent if -0.05 < L90 and U90 < +0.05;
   shown worse if L95 > 0; otherwise inconclusive. For MAE contrasts the margin is 0.03.
4. Tail calibration. Label-conditional cross-conformal (CV+) sets for the guarded policy over
   the 5 rotations: every event's out-of-fold residual comes from the one rotation whose test
   blocks hold it, so the high-risk class has all 66 local high-risk events instead of the ~11
   of one calibration split. Scored on the official events with Clopper-Pearson intervals,
   beside per-rotation split conformal with each rotation's own calibration blocks.
   alpha = 0.1, so a finite radius needs n >= 9 calibration events in a class.
5. Censored likelihood on the real data. Left-censoring at -30 with a Gaussian latent:
   a linear Tobit (``fmts_remedies.GaussianTobit``) and a boosted Tobit (XGBoost
   ``survival:aft``, normal, on t = exp(y + 30), so log t is the latent y + 30 and the floor is
   t <= 1), with and without a persistence offset, scale in 0.5, 1, 2, 4, each with and without
   the persistence guard. The forecast is the censored median max(mu, -30). One candidate is
   chosen per fit on the guard-validation rows by the guarded policy's own key (challenge loss,
   decision cost, non-floor MAE). Fitted on the frozen seed-42 split (test and official) and on
   the 5 seed-42 rotations (pooled ID), and compared with guarded and persistence.
6. Multiplicity. Every contrast added here enters one family; Holm and Benjamini-Hochberg
   adjustments are applied to its two-sided bootstrap p-values. All are exploratory.

Seeds: bootstrap generators are ``numpy.random.default_rng([42, k])`` with k fixed per
analysis (see ``STREAMS``); 2,000 draws each. ``--stage fit`` needs the raw data and XGBoost;
``--stage report`` reads only saved arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from constants import HIGH_RISK_THRESHOLD
from fmts_remedies import atom_mask, categories, mondrian_quantiles, prediction_set, set_covered

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "ml/artifacts/rt3_analyses"
OUTPUT = ROOT / "experiments/rt3_analyses.json"
SHIPPED = ROOT / "ml/artifacts/fmts_review"
SELECTOR_ARRAYS = ROOT / "ml/artifacts/selector"
ENSEMBLE = ROOT / "ml/artifacts/ensemble/esa_seed42.npz"

SEEDS = tuple(range(42, 52)) + tuple(range(1042, 1052))
ROTATIONS = 5
FLOOR = -30.0
HIGH = HIGH_RISK_THRESHOLD
BANDS = ("floor", "(-30,-10]", "(-10,-6)", "[-6,0]")
SESOI = {"esa_loss": 0.05, "mae": 0.03}
DRAWS = 2000
TIE = 1e-12
BLEND_WEIGHTS = (0.25, 0.5, 0.75)
CALL_ADD = (-6.25, -6.5, -7.0, -7.5, -8.0)
CALL_DROP = (0.5, 0.7, 0.9, 0.95)
CENSORED_SCALES = (0.5, 1.0, 2.0, 4.0)
STREAMS = {
    "bands_official": 1,
    "bands_id": 2,
    "nested_official": 3,
    "nested_id": 4,
    "selector_official": 5,
    "selector_id": 6,
    "censored_official": 7,
    "censored_id": 8,
    "censored_test": 9,
    "bands_nested_official": 10,
    "bands_nested_id": 11,
}


def stream(name):
    return np.random.default_rng([42, STREAMS[name]])


# Metrics as sums of per-event pieces, so that bootstrap weights enter by matrix products.


def loss_pieces(y, pred, high=HIGH):
    """Columns tp, fp, fn, squared error on positives, positives. Clipping follows Uriot."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    clipped = np.where(pred < high, high - 0.001, pred)
    actual, called = y >= high, clipped >= high
    return np.column_stack(
        [
            actual & called,
            ~actual & called,
            actual & ~called,
            np.where(actual, (y - clipped) ** 2, 0.0),
            actual,
        ]
    ).astype(float)


def loss_from_sums(sums):
    """Challenge loss MSE(positives) / F2. Infinite if F2 = 0, NaN without positives."""
    tp, fp, fn, sse, positives = np.moveaxis(np.asarray(sums, float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = 5 * tp + 4 * fn + fp
        f2 = np.where(denominator > 0, 5 * tp / np.where(denominator > 0, denominator, 1), 0.0)
        mse = sse / positives
        loss = np.where(f2 > 0, mse / np.where(f2 > 0, f2, 1), np.inf)
    return np.where(positives > 0, loss, np.nan)


def mean_pieces(values, mask=None):
    values = np.asarray(values, float)
    mask = np.ones(values.size, bool) if mask is None else np.asarray(mask, bool)
    return np.column_stack([np.where(mask, values, 0.0), mask]).astype(float)


def mean_from_sums(sums):
    total, count = np.moveaxis(np.asarray(sums, float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)


def pieces(kind, y, pred, mask=None):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if kind == "esa_loss":
        if mask is not None:
            raise ValueError("challenge loss is defined on all events")
        return loss_pieces(y, pred)
    if kind == "mae":
        return mean_pieces(np.abs(y - pred), mask)
    if kind == "bias":
        return mean_pieces(pred - y, mask)
    raise ValueError(kind)


def finish(kind, sums):
    return loss_from_sums(sums) if kind == "esa_loss" else mean_from_sums(sums)


def metric(kind, y, pred, mask=None):
    return float(finish(kind, pieces(kind, y, pred, mask).sum(axis=0)))


def band_index(y):
    y = np.asarray(y, float)
    atom = atom_mask(y, FLOOR)
    return np.where(atom, 0, np.where(y <= -10, 1, np.where(y < HIGH, 2, 3)))


# Bootstrap summaries.


def quantiles(draws, levels):
    """Percentiles over defined draws. An infinite loss is defined: it is a worse outcome."""
    defined = draws[~np.isnan(draws)]
    if not defined.size:
        return None
    method = "linear" if np.isfinite(defined).all() else "inverted_cdf"
    return np.quantile(defined, levels, method=method).tolist()


def two_sided_p(draws):
    """Percentile-bootstrap p-value for a zero difference, with the add-one rule."""
    defined = draws[~np.isnan(draws)]
    if defined.size == 0:
        return None
    below, above = int(np.sum(defined <= 0)), int(np.sum(defined >= 0))
    return min(1.0, 2 * (1 + min(below, above)) / (1 + defined.size))


def summarize(estimate, draws):
    return {
        "estimate": estimate,
        "ci95": quantiles(draws, [0.025, 0.975]),
        "ci90": quantiles(draws, [0.05, 0.95]),
        "p_two_sided": two_sided_p(draws),
        "undefined_draws": int(np.sum(np.isnan(draws))),
        "infinite_draws": int(np.sum(np.isinf(draws))),
    }


def tally(values):
    values = np.asarray(values, float)
    return {
        "better": int(np.sum(values < -TIE)),
        "tied": int(np.sum(np.abs(values) <= TIE)),
        "worse": int(np.sum(values > TIE)),
        "infinite": int(np.sum(np.isinf(values))),
        "undefined": int(np.sum(np.isnan(values))),
        "of": int(values.size),
    }


def spread(values):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    return {
        "mean": float(finite.mean()),
        "sd": float(finite.std(ddof=1)) if finite.size > 1 else None,
        "min": float(finite.min()),
        "median": float(np.median(finite)),
        "max": float(finite.max()),
    }


def event_bootstrap(kind, y, first, second, strata, rng, mask=None, draws=DRAWS):
    """First minus second with the fits held fixed. Events resample inside each stratum."""
    a, b = pieces(kind, y, first, mask), pieces(kind, y, second, mask)
    estimate = float(finish(kind, a.sum(0)) - finish(kind, b.sum(0)))
    strata = np.asarray(strata)
    weights = np.zeros((draws, y.size))
    for value in np.unique(strata):
        where = np.flatnonzero(strata == value)
        weights[:, where] = rng.multinomial(where.size, np.full(where.size, 1 / where.size), draws)
    values = finish(kind, weights @ a) - finish(kind, weights @ b)
    return summarize(estimate, values)


def grid_contrast(kind, y, first, second, rng, mask=None, draws=DRAWS):
    """Official design. ``first`` and ``second`` are (seeds, rotations, events) forecasts.

    The estimand is the mean contrast over the refit grid. Modes: nested (seeds, rotations and
    events resampled), fits only (events fixed) and events only (every refit kept once).
    """
    first, second = np.asarray(first, float), np.asarray(second, float)
    n_seeds, n_rot, n = first.shape
    pa = np.stack([pieces(kind, y, f, mask) for f in first.reshape(-1, n)], axis=1)
    pb = np.stack([pieces(kind, y, f, mask) for f in second.reshape(-1, n)], axis=1)
    m = pa.shape[-1]
    pa, pb = pa.reshape(n, -1), pb.reshape(n, -1)
    per_refit = finish(kind, pa.sum(0).reshape(-1, m)) - finish(kind, pb.sum(0).reshape(-1, m))
    per_refit = per_refit.reshape(n_seeds, n_rot)
    estimate = float(per_refit.mean())

    seed_counts = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), draws)
    rot_counts = rng.multinomial(n_rot, np.full(n_rot, 1 / n_rot), draws)
    event_weights = rng.multinomial(n, np.full(n, 1 / n), draws).astype(float)
    grid = seed_counts[:, :, None] * rot_counts[:, None, :] / (n_seeds * n_rot)

    nested, events_only, median = np.empty(draws), np.empty(draws), np.empty(draws)
    for start in range(0, draws, 250):
        w = event_weights[start : start + 250]
        delta = finish(kind, (w @ pa).reshape(len(w), -1, m)) - finish(
            kind, (w @ pb).reshape(len(w), -1, m)
        )
        delta = delta.reshape(len(w), n_seeds, n_rot)
        nested[start : start + 250] = weighted(grid[start : start + 250], delta, (1, 2))
        events_only[start : start + 250] = delta.mean(axis=(1, 2))
        median[start : start + 250] = weighted_median(
            delta.reshape(len(w), -1), grid[start : start + 250].reshape(len(w), -1)
        )
    fits_only = weighted(grid, np.broadcast_to(per_refit, grid.shape), (1, 2))
    flat = per_refit.reshape(1, -1)
    median_estimate = float(weighted_median(flat, np.ones_like(flat))[0])
    return {
        "estimate": estimate,
        # Added after one refit gave an infinite loss (post hoc deviation from the plan): the
        # lower weighted median over the refit grid, resampled exactly as the nested mean.
        "median_over_refits_post_hoc": summarize(median_estimate, median),
        "nested": summarize(estimate, nested),
        "fits_only": summarize(estimate, fits_only),
        "events_only": summarize(estimate, events_only),
        "refits": tally(per_refit.ravel()),
        "refit_spread": spread(per_refit.ravel()),
        "by_seed_mean": [float(v) for v in per_refit.mean(axis=1)],
        "by_rotation_mean": [float(v) for v in per_refit.mean(axis=0)],
        "variance_components": variance_components(per_refit),
    }


def weighted(weights, values, axis):
    """Weighted sum in which a refit left out of a draw (weight 0) cannot add NaN via 0 * inf."""
    with np.errstate(invalid="ignore"):
        return np.sum(np.where(weights > 0, weights * values, 0.0), axis=axis)


def weighted_median(values, weights):
    """Lower weighted median of each row; NaN if a weighted value is NaN. Infinity sorts last."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values, axis=1, kind="stable")
    v = np.take_along_axis(values, order, axis=1)
    w = np.take_along_axis(weights, order, axis=1)
    share = np.cumsum(w, axis=1) / w.sum(axis=1, keepdims=True)
    out = v[np.arange(v.shape[0]), np.argmax(share >= 0.5 - 1e-12, axis=1)]
    bad = np.any(np.isnan(values) & (weights > 0), axis=1)
    return np.where(bad, np.nan, out)


def variance_components(table):
    """Two-way crossed ANOVA without replication: seed, rotation and residual mean squares."""
    table = np.asarray(table, float)
    if not np.isfinite(table).all():
        return None
    s, r = table.shape
    grand = table.mean()
    seed_ms = r * np.sum((table.mean(1) - grand) ** 2) / (s - 1)
    rot_ms = s * np.sum((table.mean(0) - grand) ** 2) / (r - 1)
    resid = table - table.mean(1, keepdims=True) - table.mean(0, keepdims=True) + grand
    resid_ms = np.sum(resid**2) / ((s - 1) * (r - 1))
    return {
        "seed_mean_square": float(seed_ms),
        "rotation_mean_square": float(rot_ms),
        "residual_mean_square": float(resid_ms),
        "seed_variance": float(max((seed_ms - resid_ms) / r, 0.0)),
        "rotation_variance": float(max((rot_ms - resid_ms) / s, 0.0)),
    }


def pooled_contrast(kind, blocks, rng, draws=DRAWS):
    """Pooled ID design. ``blocks`` is a list of (y, first (seeds, n_b), second, mask).

    Per seed the metric pools every block, each scored by its own rotation's model. The
    estimand is the mean over seeds. Nested draws resample seeds, blocks (as clusters) and
    events inside each drawn block.
    """
    n_seeds = blocks[0][1].shape[0]
    tables = []
    for y, first, second, mask in blocks:
        pa = np.stack([pieces(kind, y, f, mask) for f in first], axis=1)
        pb = np.stack([pieces(kind, y, f, mask) for f in second], axis=1)
        tables.append((pa.reshape(y.size, -1), pb.reshape(y.size, -1)))
    m = 5 if kind == "esa_loss" else 2

    def per_seed(total_a, total_b):
        with np.errstate(invalid="ignore"):
            return finish(kind, total_a.reshape(-1, n_seeds, m)) - finish(
                kind, total_b.reshape(-1, n_seeds, m)
            )

    ta = sum(a.sum(0) for a, _ in tables)[None]
    tb = sum(b.sum(0) for _, b in tables)[None]
    point = per_seed(ta, tb)[0]
    estimate = float(point.mean())

    k = len(blocks)
    seed_counts = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), draws)
    slots = rng.integers(0, k, size=(draws, k))
    nested_a = np.zeros((draws, tables[0][0].shape[1]))
    nested_b = np.zeros_like(nested_a)
    fits_a, fits_b = np.zeros_like(nested_a), np.zeros_like(nested_a)
    events_a, events_b = np.zeros_like(nested_a), np.zeros_like(nested_a)
    sums = [(a.sum(0), b.sum(0)) for a, b in tables]
    for j in range(k):
        for b, (pa, pb) in enumerate(tables):
            rows = np.flatnonzero(slots[:, j] == b)
            n_b = pa.shape[0]
            if rows.size:
                w = rng.multinomial(n_b, np.full(n_b, 1 / n_b), rows.size).astype(float)
                nested_a[rows] += w @ pa
                nested_b[rows] += w @ pb
                fits_a[rows] += sums[b][0]
                fits_b[rows] += sums[b][1]
        # Events only: every block once, each with its own event weights.
        pa, pb = tables[j]
        w = rng.multinomial(pa.shape[0], np.full(pa.shape[0], 1 / pa.shape[0]), draws)
        events_a += w.astype(float) @ pa
        events_b += w.astype(float) @ pb

    def average(delta, counts):
        return weighted(counts / counts.sum(axis=1, keepdims=True), delta, 1)

    nested = average(per_seed(nested_a, nested_b), seed_counts)
    fits_only = average(per_seed(fits_a, fits_b), seed_counts)
    events_only = per_seed(events_a, events_b).mean(axis=1)
    return {
        "estimate": estimate,
        "nested": summarize(estimate, nested),
        "fits_only": summarize(estimate, fits_only),
        "events_only": summarize(estimate, events_only),
        "seeds": tally(point),
        "seed_spread": spread(point),
        "by_seed": [float(v) for v in point],
    }


def margin_verdict(summary, delta):
    """Superiority, non-inferiority and equivalence against the pre-set margin ``delta``."""
    if summary["ci95"] is None:
        return {"margin": delta, "verdict": "undefined (no defined draws)"}
    l95, u95 = summary["ci95"]
    l90, u90 = summary["ci90"]
    flags = {
        "superior": u95 < 0,
        "non_inferior": u90 < delta,
        "equivalent": -delta < l90 and u90 < delta,
        "shown_worse": l95 > 0,
    }
    if flags["superior"]:
        verdict = "superior (95% interval below zero)"
    elif flags["shown_worse"]:
        verdict = "worse (95% interval above zero)"
    elif flags["equivalent"]:
        verdict = f"equivalent within +/-{delta} (90% interval inside the margin)"
    elif flags["non_inferior"]:
        verdict = f"non-inferior at margin {delta}, not equivalent"
    else:
        verdict = "inconclusive at this margin"
    return {"margin": delta, **flags, "verdict": verdict}


# Decision-metric selector. Only ``fit_decision_selector`` takes outcomes, of selection rows.


def decision_candidates(rows):
    r, g, d = (np.asarray(rows[k], float) for k in ("persistence", "guarded", "direct"))
    p = np.asarray(rows["atom_probability"], float)
    highest = np.maximum.reduce([r, g, d])
    safeguarded_direct = np.where(highest >= HIGH, g, d)
    out = {
        "guarded": g,
        "persistence": r,
        "safeguarded_direct": safeguarded_direct,
        "direct": d,
    }
    for w in BLEND_WEIGHTS:
        out[f"blend_direct_persistence_{w}"] = w * d + (1 - w) * r
    for c in CALL_ADD:
        out[f"call_add_{c}"] = np.where((r >= c) & (r < HIGH), HIGH, g)
    for q in CALL_DROP:
        out[f"call_drop_{q}"] = np.where((r >= HIGH) & (p >= q), HIGH - 0.001, g)
    out["direct_add"] = np.where((d >= HIGH) & (g < HIGH), d, g)
    return out


def fit_decision_selector(rows):
    """Lowest challenge loss on the selection rows, then lowest MAE; the first wins ties."""
    y = np.asarray(rows["y"], float)
    best, key = None, None
    for name, forecast in decision_candidates(rows).items():
        loss = metric("esa_loss", y, forecast)
        candidate = (np.inf if not np.isfinite(loss) else loss, metric("mae", y, forecast))
        if key is None or candidate < key:
            best, key = name, candidate
    return best


def apply_decision_selector(rows, name):
    return decision_candidates(rows)[name]


# Cross-conformal (CV+) label-conditional sets.


def class_threshold(n, alpha):
    """Smallest number of covering folds-residuals for inclusion; <= 0 means infinite radius."""
    return int(np.floor(alpha * (n + 1) - 1)) + 1


def oof_residuals(folds):
    """``folds`` is a list of (event_id, y, forecast), one per rotation's test rows."""
    ids = np.concatenate([f[0] for f in folds])
    if np.unique(ids).size != ids.size:
        raise ValueError("an event has two out-of-fold residuals")
    out = []
    for k, (_, y, forecast) in enumerate(folds):
        out.append((k, categories(y, FLOOR, HIGH), np.abs(np.asarray(y) - forecast)))
    return out


def covering_counts(residuals, centers, values, group):
    """Per test point: class-``group`` residuals R_i with |value - mu_k(i)| <= R_i."""
    count = np.zeros(values.size)
    for k, cls, r in residuals:
        sorted_r = np.sort(r[cls == group])
        distance = np.abs(values - centers[k])
        count += sorted_r.size - np.searchsorted(sorted_r, distance, side="left")
    return count


def class_size(residuals, group):
    return int(sum(np.sum(cls == group) for _, cls, _ in residuals))


def sweep_set(residuals, centers, group, threshold, domain, chunk=400):
    """Measure of {y in domain : covering count >= threshold}, and whether it is non-empty."""
    lo_d, hi_d = domain
    n = centers.shape[1]
    measure, nonempty = np.zeros(n), np.zeros(n, bool)
    if threshold <= 0:
        return np.full(n, hi_d - lo_d), np.ones(n, bool)
    radii = [(k, r[cls == group]) for k, cls, r in residuals]
    for start in range(0, n, chunk):
        mu = centers[:, start : start + chunk]
        lows = np.concatenate([mu[k][:, None] - r[None] for k, r in radii], axis=1)
        highs = np.concatenate([mu[k][:, None] + r[None] for k, r in radii], axis=1)
        points = np.concatenate([lows, highs], axis=1)
        steps = np.concatenate([np.ones_like(lows), -np.ones_like(highs)], axis=1)
        order = np.argsort(points, axis=1, kind="stable")
        points = np.take_along_axis(points, order, axis=1)
        level = np.cumsum(np.take_along_axis(steps, order, axis=1), axis=1)
        left, right = points[:, :-1], points[:, 1:]
        inside = level[:, :-1] >= threshold
        a, b = np.maximum(left, lo_d), np.minimum(right, hi_d)
        measure[start : start + chunk] = np.sum(np.where(inside, np.maximum(b - a, 0), 0), axis=1)
        nonempty[start : start + chunk] = np.any(inside & (a <= b), axis=1)
    return measure, nonempty


def cv_plus(folds, centers, y_test, alpha, with_sets=True):
    """Label-conditional cross-conformal sets for test points with fold forecasts ``centers``."""
    residuals = oof_residuals(folds)
    centers = np.asarray(centers, float)
    y_test = np.asarray(y_test, float)
    group = categories(y_test, FLOOR, HIGH)
    sizes = {g: class_size(residuals, g) for g in range(3)}
    thresholds = {g: class_threshold(sizes[g], alpha) for g in range(3)}
    covered = np.zeros(y_test.size, bool)
    for g in range(3):
        where = group == g
        counts = covering_counts(residuals, centers[:, where], y_test[where], g)
        covered[where] = counts >= thresholds[g]
    result = {
        "class_sizes": {name: sizes[g] for g, name in enumerate(("atom", "low", "high"))},
        "class_thresholds": {name: thresholds[g] for g, name in enumerate(("atom", "low", "high"))},
        "covered": covered,
        "group": group,
    }
    if with_sets:
        atom_in = (
            covering_counts(residuals, centers, np.full(y_test.size, FLOOR), 0) >= thresholds[0]
        )
        low_w, low_any = sweep_set(residuals, centers, 1, thresholds[1], (FLOOR, HIGH))
        high_w, high_any = sweep_set(residuals, centers, 2, thresholds[2], (HIGH, 0.0))
        low_possible = atom_in | low_any
        result["review"] = ~(low_possible | high_any) | (low_possible & high_any)
        result["high_width"] = high_w
        result["width"] = low_w + high_w
    return result


def clopper_pearson(k, n, level=0.95):
    from scipy.stats import beta

    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def coverage_table(covered, group):
    out = {}
    for name, mask in (
        ("all", np.ones(group.size, bool)),
        ("atom", group == 0),
        ("low", group == 1),
        ("high", group == 2),
    ):
        k, n = int(covered[mask].sum()), int(mask.sum())
        out[name] = {
            "covered": k,
            "of": n,
            "share": k / n if n else None,
            "clopper_pearson95": clopper_pearson(k, n) if n else None,
        }
    return out


# Multiplicity.


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    m = p.size
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adjusted
    return out


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    m = p.size
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    out = np.empty(m)
    out[order] = adjusted
    return out


# Censored (Tobit-type) fits. Imports that need XGBoost stay local.


def censored_columns(train):
    from train_regressor import numeric_columns

    columns = numeric_columns(train)
    return [c for c in columns if c not in ("event_time", "mission_id", "target_time_to_tca")]


class LinearTobit:
    """Gaussian Tobit left-censored at the floor, fitted with an analytic gradient.

    Same imputation, scaling and ridge penalty as ``fmts_remedies.GaussianTobit``, whose
    finite-difference L-BFGS fit stops at its evaluation limit with 233 features.
    """

    def fit(self, x, y, floor=FLOOR, ridge=1e-5):
        from scipy.optimize import minimize
        from scipy.special import log_ndtr
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        self.floor = floor
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        z = self.scaler.fit_transform(self.imputer.fit_transform(x))
        z = np.column_stack([np.ones(len(z)), z])
        y = np.asarray(y, float)
        censored = atom_mask(y, floor)
        n = y.size

        def objective(theta):
            beta, log_sigma = theta[:-1], theta[-1]
            sigma = np.exp(log_sigma)
            mu = z @ beta
            a = (floor - mu) / sigma
            e = (y - mu) / sigma
            log_cdf = log_ndtr(a)
            ll = np.where(censored, log_cdf, -0.5 * e**2 - log_sigma - 0.5 * np.log(2 * np.pi))
            mills = np.exp(-0.5 * a**2 - 0.5 * np.log(2 * np.pi) - log_cdf)
            d_mu = np.where(censored, -mills / sigma, e / sigma)
            d_log_sigma = np.where(censored, -mills * a, e**2 - 1)
            penalty = ridge * float(np.sum(beta[1:] ** 2))
            grad_beta = -(z.T @ d_mu) / n
            grad_beta[1:] += 2 * ridge * beta[1:]
            grad = np.r_[grad_beta, -float(np.mean(d_log_sigma))]
            return -float(np.mean(ll)) + penalty, grad

        initial = np.r_[np.linalg.lstsq(z, y, rcond=None)[0], np.log(max(np.std(y), 1))]
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] * z.shape[1] + [(-5, 5)],
            options={"maxiter": 5000},
        )
        self.converged = bool(result.success)
        self.message = str(result.message)
        self.iterations = int(result.nit)
        self.theta = result.x
        return self

    def median(self, x):
        """Censored median max(mu, floor), clipped to the risk range."""
        z = self.scaler.transform(self.imputer.transform(x))
        mu = np.column_stack([np.ones(len(z)), z]) @ self.theta[:-1]
        return np.clip(mu, self.floor, 0.0)


def guard(risk, forecast):
    risk = np.asarray(risk, float)
    return np.where(risk >= HIGH, risk, forecast)


def fit_censored(parts, base):
    """Fit on ``train``, choose on ``validation``. Other parts' outcomes are never read."""
    import xgboost as xgb
    from fmts_remedies import selection_key

    train, val = parts["train"], parts["validation"]
    columns = censored_columns(train)
    x = {name: frame.reindex(columns=columns) for name, frame in parts.items()}
    y = train.y.to_numpy(dtype=float)
    censored = atom_mask(y, base["floor"], base["floor_atol"])
    time = np.exp(np.where(censored, 0.0, y - base["floor"]))
    lower, upper = np.where(censored, 0.0, time), np.where(censored, 1.0, time)
    reg = base["regressor"]
    raw = {}
    for offset in (False, True):
        margin = {n: f.risk.to_numpy(float) - base["floor"] for n, f in parts.items()}
        train_matrix = xgb.DMatrix(x["train"], base_margin=margin["train"] if offset else None)
        train_matrix.set_float_info("label_lower_bound", lower)
        train_matrix.set_float_info("label_upper_bound", upper)
        for scale in CENSORED_SCALES:
            params = {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": "normal",
                "aft_loss_distribution_scale": scale,
                "tree_method": "hist",
                "learning_rate": reg["learning_rate"],
                "max_depth": reg["max_depth"],
                "min_child_weight": reg["min_child_weight"],
                "subsample": reg["subsample"],
                "colsample_bytree": reg["colsample_bytree"],
                "reg_alpha": reg["reg_alpha"],
                "reg_lambda": reg["reg_lambda"],
                "seed": base["seed"],
                "nthread": 4,
            }
            booster = xgb.train(params, train_matrix, num_boost_round=reg["n_estimators"])
            name = f"boosted_tobit_{'offset' if offset else 'plain'}_scale{scale}"
            raw[name] = {}
            for part, frame in x.items():
                matrix = xgb.DMatrix(frame, base_margin=margin[part] if offset else None)
                mu = booster.predict(matrix, output_margin=True).astype(float) + base["floor"]
                raw[name][part] = np.clip(mu, base["floor"], 0.0)
    tobit = LinearTobit().fit(x["train"], y, base["floor"])
    raw["linear_tobit"] = {part: tobit.median(frame) for part, frame in x.items()}
    candidates = {}
    for name, forecasts in raw.items():
        candidates[name] = forecasts
        candidates[f"{name}_guarded"] = {
            part: guard(parts[part].risk.to_numpy(float), f) for part, f in forecasts.items()
        }
    yv = val.y.to_numpy(dtype=float)
    keys = {name: selection_key(yv, f["validation"], base) for name, f in candidates.items()}
    chosen = min(candidates, key=lambda name: keys[name])
    meta = {
        "chosen": chosen,
        "validation_keys": {name: list(k) for name, k in keys.items()},
        "linear_tobit_converged": tobit.converged,
        "linear_tobit_message": tobit.message,
        "linear_tobit_iterations": tobit.iterations,
        "linear_tobit_sigma": float(np.exp(tobit.theta[-1])),
        "features": len(columns),
    }
    return candidates, meta


# Fit stage.


def array_digest(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def save_arrays(path, arrays):
    np.savez_compressed(path, **arrays)
    return array_digest(arrays)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def refit_name(seed, rotation):
    return f"refit_seed{seed}_rot{rotation}"


def fit_stage(cache=CACHE, workers=3, seeds=SEEDS):
    import pandas as pd
    import scipy
    import selector
    import sklearn
    import xgboost
    from split import grouped_splits

    cfg, base = selector.read_config()
    raw_hashes = selector.check_raw_inputs()
    frame, official = selector.load_frames()
    ids = frame.event_id.to_numpy()
    flux = frame[cfg["flux_blocks"]["column"]].to_numpy()
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "manifest.json").unlink(missing_ok=True)

    def take(source, wanted):
        return source[source.event_id.isin(wanted)].copy()

    rotation_parts = {}
    for r in range(ROTATIONS):
        blocks = selector.blocks_for(f"id_rotation{r}", ids, flux, cfg)
        rotation_parts[r] = {part: take(frame, wanted) for part, wanted in blocks.items()}
        rotation_parts[r]["official"] = official
    split = grouped_splits(frame, base["seed"])
    frozen = json.loads((ROOT / "ml/artifacts/split_manifest.json").read_text(encoding="utf-8"))
    names = ("train", "validation", "calibration", "test")
    frozen_ids = {n: getattr(split, f"{n}_ids") for n in names}
    if not all(set(frozen_ids[n]) == set(frozen[n]) for n in names):
        raise ValueError("frozen split mismatch")
    frozen_parts = {n: take(frame, frozen_ids[n]) for n in names}
    frozen_parts["official"] = official

    digests, checks = {}, {}

    def refit(seed, r):
        rows, fitted = selector.fit_run(rotation_parts[r], {**base, "seed": seed})
        arrays = {**selector.pack(rows), **fitted}
        digests[refit_name(seed, r)] = save_arrays(cache / f"{refit_name(seed, r)}.npz", arrays)
        if seed == cfg["seed"]:
            saved = selector.unpack(load_arrays(SELECTOR_ARRAYS / f"id_rotation{r}.npz"))
            ok = all(
                np.array_equal(np.asarray(rows[part][field], float), saved[part][field])
                for part in saved
                for field in selector.SAVED
            )
            checks[f"seed42_rot{r}_equals_selector_arrays"] = bool(ok)
        print(f"fitted {refit_name(seed, r)}", flush=True)

    def seed_override_check():
        """``cfg['seed']`` reaches every XGBoost model as fit_sensitivity's override does."""
        rows, _ = selector.fit_run(frozen_parts, {**base, "seed": 43})
        with np.load(ENSEMBLE, allow_pickle=False) as e:
            i = int(np.flatnonzero(e["seeds"] == 43)[0])
            checks["seed43_frozen_equals_ensemble_test"] = bool(
                np.array_equal(rows["test"]["guarded"], e["test_selected"][i])
            )
            checks["seed43_frozen_equals_ensemble_official"] = bool(
                np.array_equal(rows["official"]["guarded"], e["official_selected"][i])
            )

    def censored(name, parts):
        from selector import withhold

        candidates, meta = fit_censored(withhold(parts, ("train", "validation")), base)
        arrays = {}
        for part in ("test", "official"):
            arrays[f"{part}__event_id"] = parts[part].event_id.to_numpy()
            arrays[f"{part}__y"] = parts[part].y.to_numpy(dtype=float)
            arrays[f"{part}__persistence"] = parts[part].risk.to_numpy(dtype=float)
            for cand, forecasts in candidates.items():
                arrays[f"{part}__{cand}"] = np.asarray(forecasts[part], float)
        arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
        digests[f"censored_{name}"] = save_arrays(cache / f"censored_{name}.npz", arrays)
        print(f"fitted censored_{name}: chose {meta['chosen']}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(refit, s, r) for s in seeds for r in range(ROTATIONS)]
        jobs.append(pool.submit(seed_override_check))
        jobs.append(pool.submit(censored, "frozen", frozen_parts))
        jobs += [pool.submit(censored, f"rot{r}", rotation_parts[r]) for r in range(ROTATIONS)]
        for job in jobs:
            job.result()
    if not all(checks.values()):
        raise ValueError(f"verification failed: {checks}")
    manifest = {
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "raw_sha256": raw_hashes,
        "seeds": list(seeds),
        "rotations": ROTATIONS,
        "array_sha256": dict(sorted(digests.items())),
        "verification": dict(sorted(checks.items())),
    }
    # Written last, so an interrupted fit cannot reach the report stage.
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


# Report stage.


def load_refits(cache, seeds):
    import selector

    refits = {}
    for s in seeds:
        for r in range(ROTATIONS):
            table = load_arrays(Path(cache) / f"{refit_name(s, r)}.npz")
            refits[s, r] = selector.unpack(table)
    return refits


def check_digests(cache, manifest):
    bad = []
    for name, digest in manifest["array_sha256"].items():
        if array_digest(load_arrays(Path(cache) / f"{name}.npz")) != digest:
            bad.append(name)
    if bad:
        raise ValueError(f"cached arrays differ from the manifest: {bad}")


def band_section(y, forecasts, strata, rng):
    """Per band: counts, MAE and bias per policy, and guarded minus persistence."""
    band = band_index(y)
    out = {}
    for b, name in enumerate(BANDS):
        mask = band == b
        out[name] = {
            "events": int(mask.sum()),
            "mae": {
                p: metric("mae", y, f, mask) if mask.any() else None for p, f in forecasts.items()
            },
            "bias": {
                p: metric("bias", y, f, mask) if mask.any() else None for p, f in forecasts.items()
            },
        }
        if mask.any():
            out[name]["guarded_minus_persistence_mae"] = event_bootstrap(
                "mae", y, forecasts["guarded"], forecasts["persistence"], strata, rng, mask
            )
            out[name]["guarded_minus_persistence_bias"] = event_bootstrap(
                "bias", y, forecasts["guarded"], forecasts["persistence"], strata, rng, mask
            )
    return out


def official_grid(refits, seeds, key):
    return np.stack(
        [np.stack([refits[s, r]["official"][key] for r in range(ROTATIONS)]) for s in seeds]
    )


def id_blocks_for(refits, seeds, first, second, mask_fn=None):
    blocks = []
    for r in range(ROTATIONS):
        y = refits[seeds[0], r]["test"]["y"]
        for s in seeds:
            if not np.array_equal(refits[s, r]["test"]["y"], y):
                raise ValueError("test rows differ across seeds")
        a = np.stack([first(refits[s, r]["test"]) for s in seeds])
        b = np.stack([second(refits[s, r]["test"]) for s in seeds])
        blocks.append((y, a, b, None if mask_fn is None else mask_fn(y)))
    return blocks


def section_bands(refits, seeds, family):
    official = load_arrays(SHIPPED / "esa_seed42_official_predictions.npz")
    y = official["y"]
    forecasts = {
        "persistence": official["persistence"],
        "guarded": official["decision_hurdle"],
        "direct": official["direct"].astype(float),
    }
    out = {
        "official_seed42_frozen": band_section(
            y, forecasts, np.zeros(y.size), stream("bands_official")
        )
    }
    import selector

    parts = [
        selector.unpack(load_arrays(SELECTOR_ARRAYS / f"id_rotation{r}.npz"))["test"]
        for r in range(ROTATIONS)
    ]
    yid = np.concatenate([p["y"] for p in parts])
    strata = np.concatenate([np.full(p["y"].size, r) for r, p in enumerate(parts)])
    pooled = {
        k: np.concatenate([p[k] for p in parts]) for k in ("persistence", "guarded", "direct")
    }
    out["pooled_id_seed42"] = band_section(yid, pooled, strata, stream("bands_id"))

    # Nested over the refit grid: guarded minus persistence MAE per band.
    grid_g = official_grid(refits, seeds, "guarded")
    grid_p = official_grid(refits, seeds, "persistence")
    yo = refits[seeds[0], 0]["official"]["y"]
    band = band_index(yo)
    rng = stream("bands_nested_official")
    nested_official, nested_id = {}, {}
    for b, name in enumerate(BANDS):
        result = grid_contrast("mae", yo, grid_g, grid_p, rng, band == b)
        nested_official[name] = result
        family.append(
            (f"band {name}: guarded - persistence MAE, official, nested", result["nested"])
        )
    rng = stream("bands_nested_id")
    for b, name in enumerate(BANDS):
        blocks = id_blocks_for(
            refits,
            seeds,
            lambda t: t["guarded"],
            lambda t: t["persistence"],
            lambda yy, b=b: band_index(yy) == b,
        )
        result = pooled_contrast("mae", blocks, rng)
        nested_id[name] = result
        family.append(
            (f"band {name}: guarded - persistence MAE, pooled ID, nested", result["nested"])
        )
    out["nested_official_mae"] = nested_official
    out["nested_pooled_id_mae"] = nested_id
    out["y_equal_minus6"] = {
        "official": int(np.sum(y == HIGH)),
        "pooled_id": int(np.sum(yid == HIGH)),
    }
    return out


def section_nested(refits, seeds, family, cache=CACHE):
    yo = refits[seeds[0], 0]["official"]["y"]
    grid_g = official_grid(refits, seeds, "guarded")
    grid_p = official_grid(refits, seeds, "persistence")
    rng = stream("nested_official")
    out = {"official": {}, "pooled_id": {}}
    for kind in ("esa_loss", "mae"):
        result = grid_contrast(kind, yo, grid_g, grid_p, rng)
        out["official"][kind] = result
        family.append((f"guarded - persistence {kind}, official, nested", result["nested"]))
    rng = stream("nested_id")
    for kind in ("esa_loss", "mae"):
        blocks = id_blocks_for(refits, seeds, lambda t: t["guarded"], lambda t: t["persistence"])
        result = pooled_contrast(kind, blocks, rng)
        out["pooled_id"][kind] = result
        family.append((f"guarded - persistence {kind}, pooled ID, nested", result["nested"]))
    with np.load(ENSEMBLE, allow_pickle=False) as e:
        ye, risk = e["official_y"], e["official_risk"]
        frozen = {
            kind: [metric(kind, ye, f) - metric(kind, ye, risk) for f in e["official_selected"]]
            for kind in ("esa_loss", "mae")
        }
        out["frozen_split_20_seeds_official"] = {
            "source": "ml/artifacts/ensemble/esa_seed42.npz (saved per-seed selected policy)",
            "seeds": e["seeds"].tolist(),
            **{
                kind: {"refits": tally(v), "spread": spread(v), "by_seed": v}
                for kind, v in frozen.items()
            },
        }
    out["persistence_official_esa_loss"] = metric("esa_loss", yo, grid_p[0, 0])
    chosen = {}
    for s in seeds:
        for r in range(ROTATIONS):
            table = load_arrays(Path(cache) / f"{refit_name(s, r)}.npz")
            threshold, weight, keep = table["guarded_parameters"].tolist()
            key = f"threshold {threshold}, weight {weight}, guard {bool(keep)}"
            entry = chosen.setdefault(key, {"refits": 0, "rotations": set()})
            entry["refits"] += 1
            entry["rotations"].add(r)
    out["selected_guarded_parameters"] = {
        key: {"refits": v["refits"], "rotations": sorted(v["rotations"])}
        for key, v in sorted(chosen.items(), key=lambda kv: (-kv[1]["refits"], kv[0]))
    }
    loss = official_grid(refits, seeds, "guarded")
    infinite = [
        {"seed": s, "rotation": r}
        for i, s in enumerate(seeds)
        for r in range(ROTATIONS)
        if not np.isfinite(metric("esa_loss", yo, loss[i, r]))
    ]
    out["refits_with_infinite_official_loss"] = infinite
    return out


def section_selector(refits, seeds, family):
    choices = {}
    for s in seeds:
        for r in range(ROTATIONS):
            choices[s, r] = fit_decision_selector(refits[s, r]["selector"])
    counts = {}
    for name in choices.values():
        counts[name] = counts.get(name, 0) + 1
    yo = refits[seeds[0], 0]["official"]["y"]
    sel_official = np.stack(
        [
            np.stack(
                [
                    apply_decision_selector(refits[s, r]["official"], choices[s, r])
                    for r in range(ROTATIONS)
                ]
            )
            for s in seeds
        ]
    )
    out = {
        "candidates": list(decision_candidates(refits[seeds[0], 0]["selector"])),
        "choices": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "seed42_choices": [choices[42, r] for r in range(ROTATIONS)] if 42 in seeds else None,
        "sesoi": SESOI,
        "official": {},
        "pooled_id": {},
    }
    rng = stream("selector_id")
    for other in ("guarded", "persistence"):
        for kind in ("esa_loss", "mae"):
            blocks = []
            for r in range(ROTATIONS):
                y = refits[seeds[0], r]["test"]["y"]
                a = np.stack(
                    [apply_decision_selector(refits[s, r]["test"], choices[s, r]) for s in seeds]
                )
                b = np.stack([refits[s, r]["test"][other] for s in seeds])
                blocks.append((y, a, b, None))
            result = pooled_contrast(kind, blocks, rng)
            result["margin"] = margin_verdict(result["nested"], SESOI[kind])
            out["pooled_id"][f"selector_minus_{other}_{kind}"] = result
            if kind == "esa_loss":
                family.append(
                    (f"decision selector - {other} esa_loss, pooled ID, nested", result["nested"])
                )
    rng = stream("selector_official")
    for other in ("guarded", "persistence"):
        for kind in ("esa_loss", "mae"):
            result = grid_contrast(kind, yo, sel_official, official_grid(refits, seeds, other), rng)
            result["margin"] = margin_verdict(result["nested"], SESOI[kind])
            result["margin_median_post_hoc"] = margin_verdict(
                result["median_over_refits_post_hoc"], SESOI[kind]
            )
            out["official"][f"selector_minus_{other}_{kind}"] = result
            if kind == "esa_loss":
                family.append(
                    (f"decision selector - {other} esa_loss, official, nested", result["nested"])
                )
    primary = out["pooled_id"]["selector_minus_guarded_esa_loss"]
    out["primary"] = {
        "contrast": "decision selector minus guarded, challenge loss, pooled ID test blocks",
        "estimate": primary["estimate"],
        "nested": primary["nested"],
        **primary["margin"],
    }
    return out


def section_conformal(refits, seeds, alpha, base):
    yo = refits[seeds[0], 0]["official"]["y"]
    out = {"alpha": alpha, "minimum_class_size_for_finite_radius": None, "by_policy": {}}
    n = 1
    while class_threshold(n, alpha) <= 0:
        n += 1
    out["minimum_class_size_for_finite_radius"] = n
    for policy in ("guarded", "persistence"):
        per_seed = []
        main = None
        for s in seeds:
            folds = [
                (
                    refits[s, r]["test"]["event_id"],
                    refits[s, r]["test"]["y"],
                    refits[s, r]["test"][policy],
                )
                for r in range(ROTATIONS)
            ]
            centers = np.stack([refits[s, r]["official"][policy] for r in range(ROTATIONS)])
            result = cv_plus(folds, centers, yo, alpha, with_sets=(s == seeds[0]))
            table = coverage_table(result["covered"], result["group"])
            per_seed.append(table["high"]["share"])
            if s == seeds[0]:
                high = result["group"] == 2
                main = {
                    "seed": s,
                    "class_sizes": result["class_sizes"],
                    "class_thresholds": result["class_thresholds"],
                    "coverage": table,
                    "review": {
                        "count": int(result["review"].sum()),
                        "of": int(yo.size),
                        "share": float(result["review"].mean()),
                    },
                    "high_set_width_mean_on_high_events": float(result["high_width"][high].mean()),
                    "width_mean": float(result["width"].mean()),
                }
        split = []
        for r in range(ROTATIONS):
            ref = refits[seeds[0], r]
            q = mondrian_quantiles(ref["calibration"]["y"], ref["calibration"][policy], base)
            sets = prediction_set(ref["official"][policy], q, base)
            covered = set_covered(yo, sets, base)
            table = coverage_table(covered, categories(yo, FLOOR, HIGH))
            high = categories(yo, FLOOR, HIGH) == 2
            split.append(
                {
                    "rotation": r,
                    "calibration_high_events": q["2"]["n"],
                    "high_radius": q["2"]["q"] if np.isfinite(q["2"]["q"]) else None,
                    "coverage": table,
                    "review_share": float(sets["review"].mean()),
                    "high_set_width_mean_on_high_events": float(
                        (np.maximum(sets["high_hi"] - sets["high_lo"], 0))[high].mean()
                    ),
                }
            )
        out["by_policy"][policy] = {
            "cross_conformal_seed42": main,
            "cross_conformal_high_coverage_by_seed": {
                "seeds": list(seeds),
                "share": per_seed,
                "spread": spread(per_seed),
            },
            "split_conformal_seed42_by_rotation": split,
        }
    return out


def section_censored(cache, refits, family):
    def load(name):
        table = load_arrays(Path(cache) / f"censored_{name}.npz")
        return table, json.loads(str(table["meta"]))

    out = {"fits": {}}
    frozen, meta = load("frozen")
    out["fits"]["frozen"] = meta
    chosen = meta["chosen"]
    shipped = {
        p: load_arrays(SHIPPED / f"esa_seed42_{p}_predictions.npz") for p in ("test", "official")
    }
    for part in ("test", "official"):
        if not np.array_equal(frozen[f"{part}__event_id"], shipped[part]["event_id"]):
            raise ValueError("censored rows differ from the shipped order")
        y = frozen[f"{part}__y"]
        forecasts = {
            "censored_selected": frozen[f"{part}__{chosen}"],
            "guarded": shipped[part]["decision_hurdle"],
            "persistence": shipped[part]["persistence"],
        }
        candidates = sorted(
            k.split("__", 1)[1]
            for k in frozen
            if k.startswith(f"{part}__")
            and k.split("__", 1)[1] not in ("event_id", "y", "persistence")
        )
        section = {
            "metrics": {
                name: {k: metric(k, y, f) for k in ("esa_loss", "mae")}
                for name, f in forecasts.items()
            },
            "all_candidates": {
                c: {k: metric(k, y, frozen[f"{part}__{c}"]) for k in ("esa_loss", "mae")}
                for c in candidates
            },
            "contrasts": {},
        }
        rng = stream(f"censored_{'official' if part == 'official' else 'test'}")
        for other in ("guarded", "persistence"):
            for kind in ("esa_loss", "mae"):
                result = event_bootstrap(
                    kind, y, forecasts["censored_selected"], forecasts[other], np.zeros(y.size), rng
                )
                section["contrasts"][f"censored_minus_{other}_{kind}"] = result
                if part == "official":
                    family.append(
                        (f"censored - {other} {kind}, official, seed-42 frozen fit", result)
                    )
        section["bands_mae"] = band_mae(y, forecasts)
        out[f"frozen_{part}"] = section

    ys, fc, gd, ps, strata = [], [], [], [], []
    for r in range(ROTATIONS):
        table, meta = load(f"rot{r}")
        out["fits"][f"rot{r}"] = meta
        ref = refits[42, r]["test"]
        if not np.array_equal(table["test__event_id"], ref["event_id"]):
            raise ValueError("censored rotation rows differ from the refit order")
        ys.append(ref["y"])
        fc.append(table[f"test__{meta['chosen']}"])
        gd.append(ref["guarded"])
        ps.append(ref["persistence"])
        strata.append(np.full(ref["y"].size, r))
    y, fc, gd, ps, strata = map(np.concatenate, (ys, fc, gd, ps, strata))
    section = {
        "metrics": {
            name: {k: metric(k, y, f) for k in ("esa_loss", "mae")}
            for name, f in (("censored_selected", fc), ("guarded", gd), ("persistence", ps))
        },
        "contrasts": {},
    }
    section["bands_mae"] = band_mae(y, {"censored_selected": fc, "guarded": gd, "persistence": ps})
    rng = stream("censored_id")
    for other, f in (("guarded", gd), ("persistence", ps)):
        for kind in ("esa_loss", "mae"):
            result = event_bootstrap(kind, y, fc, f, strata, rng)
            section["contrasts"][f"censored_minus_{other}_{kind}"] = result
            family.append((f"censored - {other} {kind}, pooled ID, seed-42 rotation fits", result))
    out["pooled_id_seed42"] = section
    for meta in out["fits"].values():
        # The optimiser bounds log sigma to [-5, 5]; a fit at the bound is degenerate.
        meta["linear_tobit_sigma_at_upper_bound"] = bool(
            meta["linear_tobit_sigma"] >= np.exp(5.0) * (1 - 1e-9)
        )
    return out


def band_mae(y, forecasts):
    """Descriptive MAE per final-risk band; no interval and no family member."""
    band = band_index(y)
    return {
        name: {
            "events": int(np.sum(band == b)),
            **{p: metric("mae", y, f, band == b) for p, f in forecasts.items()},
        }
        for b, name in enumerate(BANDS)
    }


PRIOR_ANALYSES = (
    ("Remedy grid and category sets, seed-42 split", "ml/artifacts/fmts_review", None),
    ("Five overlapping redraws (seeds 42-46)", "ml/artifacts/fmts_review", None),
    ("Official transfer", "ml/artifacts/fmts_review", None),
    ("Simulation (60 runs)", "ml/artifacts/fmts_review", None),
    ("Workload audit", "experiments/review_budget.json", "review_budget.json"),
    ("Prevalence audit", "experiments/atom_shift.json", "atom_shift.json"),
    ("Floor audit", "experiments/floor_audit.json", "floor_audit.json"),
    ("Selector test on ID and flux blocks", "experiments/selector.json", "selector.json"),
    ("Windows refit", "experiments/refit_windows.json", "refit_windows.json"),
    ("Linux refit", "experiments/refit_linux.json", "refit_linux.json"),
    (
        "XGBoost seed and thread sensitivity",
        "experiments/fit_sensitivity.json",
        "fit_sensitivity.json",
    ),
    ("Seed ensembles", "experiments/ensemble_audit.json", "ensemble_audit.json"),
    ("Platform determinism probe", "experiments/platform_probe.json", "platform_probe.json"),
    ("Alert-layer audit", "experiments/alert_audit.json", "alert_audit.json"),
    ("Temporal proxy", "experiments/temporal_proxy.json", "temporal_proxy.json"),
)


def count_keys(value, suffixes):
    """Keys ending in one of ``suffixes``: a rough tally of reported intervals or p-values."""
    if isinstance(value, dict):
        return sum(k.endswith(suffixes) + count_keys(v, suffixes) for k, v in value.items())
    if isinstance(value, list):
        return sum(count_keys(v, suffixes) for v in value)
    return 0


def section_multiplicity(family):
    labels = [label for label, _ in family]
    p = np.array([np.nan if s["p_two_sided"] is None else s["p_two_sided"] for _, s in family])
    defined = np.isfinite(p)
    h, bh = np.full(p.size, np.nan), np.full(p.size, np.nan)
    h[defined], bh[defined] = holm(p[defined]), benjamini_hochberg(p[defined])
    prior = []
    for name, record, report in PRIOR_ANALYSES:
        row = {"analysis": name, "record": record}
        if report is not None:
            path = ROOT / "experiments" / report
            recorded = json.loads(path.read_text(encoding="utf-8"))
            row["interval_keys"] = count_keys(recorded, ("ci95",))
            row["p_value_keys"] = count_keys(recorded, ("_p", "p_value"))
        prior.append(row)
    return {
        "status": "exploratory; every analysis reuses labels examined in earlier rounds",
        "prior_analyses": prior,
        "prior_interval_keys_total": sum(row.get("interval_keys", 0) for row in prior),
        "prior_p_value_keys_total": sum(row.get("p_value_keys", 0) for row in prior),
        "tally_note": (
            "Keys ending in ci95 or _p/p_value in each JSON record. Records that report only "
            "counts or point values have none, so this is a rough lower bound on comparisons."
        ),
        "family_size": int(p.size),
        "p_values": "two-sided percentile-bootstrap p with the add-one rule",
        "comparisons": [
            {
                "contrast": label,
                "estimate": s["estimate"],
                "ci95": s["ci95"],
                "p": None if not np.isfinite(pi) else float(pi),
                "holm": None if not np.isfinite(hi) else float(hi),
                "bh": None if not np.isfinite(bi) else float(bi),
                "holm_below_0.05": bool(np.isfinite(hi) and hi < 0.05),
                "bh_below_0.05": bool(np.isfinite(bi) and bi < 0.05),
            }
            for (label, s), pi, hi, bi in zip(family, p, h, bh, strict=True)
        ],
        "labels": labels,
    }


def build_report(cache=CACHE, seeds=SEEDS):
    import selector

    cache = Path(cache)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    check_digests(cache, manifest)
    _, base = selector.read_config()
    refits = load_refits(cache, seeds)
    family = []
    report = {
        "analysis": "exploratory red-team round 3 analyses (post hoc; not confirmatory)",
        "pre_specification": "ml/src/rt3_analyses.py module docstring, written before any run",
        "commands": [
            ".venv/r2/Scripts/python.exe scripts/rt3_analyses.py --stage fit",
            ".venv/r2/Scripts/python.exe scripts/rt3_analyses.py --stage report",
        ],
        "seeds": {
            "xgboost_refits": list(seeds),
            "rotations": ROTATIONS,
            "censored_fit": 42,
            "bootstrap": {
                "generator": "numpy default_rng([42, k])",
                "streams": STREAMS,
                "draws": DRAWS,
            },
        },
        "fit_manifest": manifest,
        "report_environment": {"numpy": np.__version__, "python": sys.version.split()[0]},
    }
    report["risk_bands"] = section_bands(refits, seeds, family)
    report["nested_uncertainty"] = section_nested(refits, seeds, family, cache)
    report["decision_selector"] = section_selector(refits, seeds, family)
    report["tail_calibration"] = section_conformal(refits, seeds, base["alpha"], base)
    report["censored_likelihood"] = section_censored(cache, refits, family)
    report["multiplicity"] = section_multiplicity(family)
    return report


def clean(value):
    """JSON-safe: ten decimals, NaN as null, infinity as "inf", NumPy scalars as Python."""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if np.isnan(value):
            return None
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return round(value, 10) + 0.0
    return value


def write_report(report, output=OUTPUT):
    import selector

    text = selector.render(clean(report)) + "\n"
    Path(output).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("fit", "report", "all"), default="report")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    if args.stage in ("fit", "all"):
        fit_stage(args.cache, args.workers)
    if args.stage in ("report", "all"):
        digest = write_report(build_report(args.cache), args.output)
        print(f"wrote {args.output} sha256 {digest}")


if __name__ == "__main__":
    main()
