"""Cross-platform deterministic variant of the FMTS fit.

This is an ADDITIONAL variant, clearly separate from the frozen protocol in
``fmts_review.py``. The frozen fit is not changed. It is not imported or called with
other settings here. The variant exists because the frozen XGBoost fits
(``subsample=0.85``, ``colsample_bytree=0.8``, ``n_jobs=4``) give different archives on
Windows and Linux, and on Windows also for each thread count (see
``docs/PLATFORM_DETERMINISM.md``).

What the variant changes, and why:

* **No randomness inside XGBoost.** ``subsample=1`` and ``colsample_bytree=1``, so
  XGBoost's C++ samplers (whose results depend on the platform's standard library) are
  never used. ``tree_method="hist"``, ``nthread=1`` by default.
* **Row subsampling outside XGBoost (variant ``pcg64_rows``).** Each boosting round
  draws its row mask from a NumPy ``Generator(PCG64)`` stream, which is the same on
  every platform. Rows outside the mask get gradient and hessian zero. That is what
  XGBoost's own uniform row sampler does (``subsample=0.85``), with another random source.
  Variant ``nosample`` uses no row sampling at all. Column subsampling is not emulated
  in either variant.
* **Gradients and probabilities computed here.** Every booster is trained with a custom
  objective, so XGBoost never evaluates a transcendental function. ``exp``, ``log`` and
  the logistic function below use only IEEE-754 basic operations (``+ - * /``, exact
  ``frexp``/``ldexp``/``rint``). Every platform rounds these the same way, unlike
  ``libm`` or NumPy's CPU-dispatched SIMD loops.
* **Deterministic Platt scaling.** The frozen fit calibrates with scikit-learn
  ``LogisticRegression(C=1e6)`` (L-BFGS, BLAS, stops at ``tol=1e-4``). Here the same
  penalised likelihood is solved by Newton's method to convergence, with ``math.fsum``
  (exactly rounded) for every reduction.
* **Canonical inputs.** Features are cast to float32, which XGBoost does anyway. Every
  NaN becomes the canonical quiet NaN and ``-0.0`` becomes ``+0.0``, so values XGBoost
  would treat as equal also have equal bits.
* **No Gaussian Tobit.** The known-clipping Tobit (a SciPy L-BFGS fit, not XGBoost, and
  not part of the policy) is left out.

Everything after the fits (candidate grid, selection key, old-hurdle threshold, conformal
sets) is the frozen code from ``fmts_review`` and ``fmts_remedies``.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import xgboost as xgb
from fmts_remedies import atom_mask, point_report, selection_key
from train_regressor import numeric_columns

VARIANTS = {
    # Row-sampling rate inside each boosting round (None: every row, every round).
    "nosample": {"row_rate": None},
    "pcg64_rows": {"row_rate": 0.85},
}
DEFAULT_VARIANT = "pcg64_rows"
# Hyperparameters replaced by the variant; every other frozen value is kept.
REPLACED = {"subsample": 1.0, "colsample_bytree": 1.0, "tree_method": "hist"}
_MODEL_INDEX = {"direct": 0, "residual": 1, "conditional": 2, "classifier": 3}

# Cody-Waite split of ln 2: LN2_HI has 32 significant bits, so k * LN2_HI is exact for
# |k| < 2**20.
LN2_HI = 6.93147180369123816490e-01
LN2_LO = 1.90821492927058770002e-10
SQRT_HALF = 0.70710678118654752440


def _horner(z, coefficients):
    result = np.full_like(z, coefficients[0])
    for c in coefficients[1:]:
        result = result * z + c
    return result


_EXP_TAYLOR = [1.0 / math.factorial(k) for k in range(17, -1, -1)]


def det_exp(x):
    """exp(x) from basic IEEE operations only; |relative error| < 1e-15."""
    x = np.clip(np.asarray(x, dtype=np.float64), -745.0, 709.0)
    k = np.rint(x / LN2_HI)
    r = (x - k * LN2_HI) - k * LN2_LO
    # |r| <= 0.35; the degree-17 Taylor tail is below 1e-22.
    return np.ldexp(_horner(r, _EXP_TAYLOR), k.astype(np.int32))


def det_log(x):
    """Natural log of positive finite x from basic IEEE operations only."""
    x = np.asarray(x, dtype=np.float64)
    if np.any(~(x > 0)) or not np.isfinite(x).all():
        raise ValueError("det_log needs positive finite input")
    m, e = np.frexp(x)
    small = m < SQRT_HALF
    m = np.where(small, m * 2.0, m)
    e = (e - small).astype(np.float64)
    s = (m - 1.0) / (m + 1.0)
    s2 = s * s
    # log(m) = 2 atanh(s), |s| <= 0.1716; the series tail after s**25 is below 1e-21.
    series = _horner(s2, [1.0 / (2 * k + 1) for k in range(12, -1, -1)])
    return (e * LN2_HI + 2.0 * s * series) + e * LN2_LO


def det_sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    t = det_exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + t), t / (1.0 + t))


def det_logit(p):
    p = np.asarray(p, dtype=np.float64)
    return det_log(p / (1.0 - p))


def fsum(values):
    return math.fsum(np.asarray(values, dtype=np.float64).ravel().tolist())


def ols_slope(values, times):
    """``features._slope`` (same estimator and edge rules) with exactly rounded sums.

    The frozen slope uses ``np.linalg.lstsq``, whose LAPACK/BLAS result differs in the
    last bits between platforms. Closed-form OLS with ``math.fsum`` does not.
    """
    if len(values) < 2:
        return 0.0
    t = np.asarray(times, dtype=np.float64)
    z = np.asarray(values, dtype=np.float64)
    if np.allclose(t, t[0]):
        return 0.0
    if not (np.isfinite(t).all() and np.isfinite(z).all()):
        return float("nan")
    tl, zl = t.tolist(), z.tolist()
    n = len(tl)
    t_mean, z_mean = math.fsum(tl) / n, math.fsum(zl) / n
    dt = [a - t_mean for a in tl]
    sxy = math.fsum(d * (b - z_mean) for d, b in zip(dt, zl))
    sxx = math.fsum(d * d for d in dt)
    # time_to_tca decreases toward TCA; negate so positive means rising toward TCA.
    return -(sxy / sxx)


def deterministic_slopes(events):
    """The ``*_slope`` feature columns of ``build_feature_table(events)``, recomputed."""
    import pandas as pd
    from constants import TREND_COLUMNS

    rows = []
    for event in events:
        history = event["history"].copy()
        for side in ("t", "c"):
            history[f"log_{side}_position_covariance_det"] = np.log(
                history[f"{side}_position_covariance_det"].clip(lower=1e-12)
            )
        times = history["time_to_tca"].astype(float).to_numpy()
        rows.append(
            {
                f"{c}_slope": ols_slope(history[c].astype(float).to_numpy(), times)
                for c in TREND_COLUMNS
            }
        )
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


def with_deterministic_slopes(table, events):
    """Replace the slope columns of a frozen feature table (rows in event order)."""
    slopes = deterministic_slopes(events)
    if len(slopes) != len(table):
        raise ValueError("feature table and events are not aligned")
    out = table.copy()
    for column in slopes.columns:
        out[column] = slopes[column].to_numpy()
    return out


def canonical_features(frame):
    """float32 matrix with canonical NaN and no negative zero."""
    values = frame.to_numpy(dtype=np.float32, na_value=np.nan)
    values = np.where(np.isnan(values), np.float32(np.nan), values).astype(np.float32)
    return values + np.float32(0.0)


def array_digest(array):
    """SHA-256 over dtype, shape and C-order bytes."""
    array = np.ascontiguousarray(array)
    header = f"{array.dtype.str}|{list(array.shape)}|".encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def row_masks(seed, model, n_rows, rate):
    """One platform-independent row mask per boosting round."""
    if rate is None:
        return None
    stream = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, model])))

    def draw():
        return (stream.random(n_rows) < rate).astype(np.float64)

    return draw


class Booster:
    """Squared-error or logistic boosting with a custom objective."""

    def __init__(self, params, seed, model, rate, n_jobs=1, logistic=False, pos_weight=1.0):
        self.params = params
        self.seed = seed
        self.model = model
        self.rate = rate
        self.n_jobs = n_jobs
        self.logistic = logistic
        self.pos_weight = pos_weight

    def fit(self, x, y):
        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        weight = np.where(y > 0.5, self.pos_weight, 1.0) if self.logistic else np.ones(n)
        if self.logistic:
            # Intercept: log-odds of the weighted floor fraction.
            fraction = fsum(weight * y) / fsum(weight)
            self.base = float(det_logit(np.array([fraction]))[0])
        else:
            self.base = fsum(y) / n
        draw = row_masks(self.seed, self.model, n, self.rate)

        def objective(margin, _dtrain):
            margin = np.asarray(margin, dtype=np.float64)
            if self.logistic:
                p = det_sigmoid(margin)
                grad = weight * (p - y)
                hess = weight * np.maximum(p * (1.0 - p), 1e-16)
            else:
                grad, hess = margin - y, np.ones(n)
            if draw is not None:
                mask = draw()
                grad, hess = grad * mask, hess * mask
            return grad, hess

        params = {
            "max_depth": self.params["max_depth"],
            "learning_rate": self.params["learning_rate"],
            "min_child_weight": self.params["min_child_weight"],
            "reg_alpha": self.params.get("reg_alpha", 0.0),
            "reg_lambda": self.params.get("reg_lambda", 1.0),
            **REPLACED,
            "nthread": self.n_jobs,
            "seed": self.seed,
            "base_score": self.base,
            "disable_default_eval_metric": 1,
            "objective": "reg:squarederror",
        }
        dtrain = xgb.DMatrix(x, label=y, nthread=self.n_jobs, missing=np.nan)
        self.booster = xgb.train(
            params, dtrain, num_boost_round=self.params["n_estimators"], obj=objective
        )
        return self

    def margin(self, x):
        data = xgb.DMatrix(x, nthread=self.n_jobs, missing=np.nan)
        return self.booster.predict(data, output_margin=True).astype(np.float64)

    def predict(self, x):
        margin = self.margin(x)
        return det_sigmoid(margin) if self.logistic else margin


def platt(score, target, c=1e6, max_iter=200):
    """Newton solve of C * sum(log loss) + coef**2 / 2 (scikit-learn's objective)."""
    score = np.asarray(score, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    coef, intercept = 0.0, 0.0
    for iteration in range(1, max_iter + 1):
        p = det_sigmoid(coef * score + intercept)
        r = p - target
        w = p * (1.0 - p)
        g0, g1 = c * fsum(r * score) + coef, c * fsum(r)
        h00, h01, h11 = c * fsum(w * score * score) + 1.0, c * fsum(w * score), c * fsum(w)
        det = h00 * h11 - h01 * h01
        step0 = (h11 * g0 - h01 * g1) / det
        step1 = (h00 * g1 - h01 * g0) / det
        coef, intercept = coef - step0, intercept - step1
        if abs(step0) <= 1e-13 * (1.0 + abs(coef)) and abs(step1) <= 1e-13 * (1.0 + abs(intercept)):
            return coef, intercept, iteration
    raise RuntimeError("Platt scaling did not converge")


def _logit_clipped(p):
    return det_logit(np.clip(p, 1e-6, 1 - 1e-6))


def fit_systems(parts, cfg, variant=DEFAULT_VARIANT, n_jobs=1):
    """Same outputs as ``fmts_review.fit_systems`` (without the Tobit)."""
    rate = VARIANTS[variant]["row_rate"]
    seed = cfg["seed"]
    train, val = parts["train"], parts["validation"]
    columns = numeric_columns(train)
    columns = [c for c in columns if c not in ("event_time", "mission_id", "target_time_to_tca")]
    x = {name: canonical_features(frame.reindex(columns=columns)) for name, frame in parts.items()}
    reg = cfg["regressor"]

    def regressor(model, rows, target):
        return Booster(reg, seed, _MODEL_INDEX[model], rate, n_jobs).fit(rows, target)

    y_train = train.y.to_numpy(dtype=np.float64)
    risk_train = train.risk.to_numpy(dtype=np.float64)
    direct = regressor("direct", x["train"], y_train)
    residual = regressor("residual", x["train"], y_train - risk_train)
    nonfloor = ~atom_mask(y_train)
    conditional = regressor("conditional", x["train"][nonfloor], (y_train - risk_train)[nonfloor])
    label = (~nonfloor).astype(np.float64)
    classifier = Booster(
        cfg["classifier"],
        seed,
        _MODEL_INDEX["classifier"],
        rate,
        n_jobs,
        logistic=True,
        pos_weight=float(nonfloor.sum()) / float(label.sum()),
    ).fit(x["train"], label)
    raw = {name: classifier.predict(xx) for name, xx in x.items()}
    coef, intercept, iterations = platt(
        _logit_clipped(raw["validation"]), atom_mask(val.y.to_numpy()).astype(np.float64)
    )
    probability = {
        name: det_sigmoid(coef * _logit_clipped(p) + intercept) for name, p in raw.items()
    }
    nonfloor_pred = {
        name: np.clip(frame.risk.to_numpy() + conditional.predict(x[name]), -30, 0)
        for name, frame in parts.items()
    }
    predictions = {}
    for name, frame in parts.items():
        risk = frame.risk.to_numpy()
        mean = probability[name] * cfg["floor"] + (1 - probability[name]) * nonfloor_pred[name]
        predictions[name] = {
            "persistence": risk,
            "direct": direct.predict(x[name]),
            "residual": risk + residual.predict(x[name]),
            "mixture_mean": mean,
        }
    y_val = val.y.to_numpy()
    val_nonfloor = nonfloor_pred["validation"]
    old_curve = {
        float(t): float(
            np.mean(np.abs(y_val - np.where(raw["validation"] >= t, -30, val_nonfloor)))
        )
        for t in np.linspace(0.05, 0.95, 19)
    }
    old_threshold = min(old_curve, key=old_curve.get)
    candidates = {}
    for threshold in cfg["hurdle_thresholds"]:
        for weight in cfg["blend_weights"]:
            for guard in (False, True):
                point = np.where(
                    probability["validation"] >= threshold, -30, nonfloor_pred["validation"]
                )
                point = weight * point + (1 - weight) * val.risk.to_numpy()
                if guard:
                    point = np.where(val.risk >= -6, val.risk, point)
                candidates[(threshold, weight, guard)] = point
    keys = {k: selection_key(y_val, pred, cfg) for k, pred in candidates.items()}
    chosen = min(candidates, key=keys.get)
    for name, frame in parts.items():
        predictions[name]["old_hurdle"] = np.where(
            raw[name] >= old_threshold, -30, nonfloor_pred[name]
        )
        threshold, weight, guard = chosen
        point = np.where(probability[name] >= threshold, -30, nonfloor_pred[name])
        point = weight * point + (1 - weight) * frame.risk.to_numpy()
        if guard:
            point = np.where(frame.risk >= -6, frame.risk, point)
        predictions[name]["decision_hurdle"] = point
    ranked = sorted(keys, key=keys.get)
    selection = {
        "variant": variant,
        "row_rate": rate,
        "n_jobs": n_jobs,
        "old_mae_threshold": old_threshold,
        "old_threshold_curve": old_curve,
        "decision_parameters": list(chosen),
        "decision_runner_up": list(ranked[1]),
        "decision_keys": {"chosen": list(keys[chosen]), "runner_up": list(keys[ranked[1]])},
        "platt": {"coefficient": coef, "intercept": intercept, "newton_iterations": iterations},
        "validation_decision_hurdle": point_report(y_val, candidates[chosen], cfg),
        "features": len(columns),
    }
    return predictions, raw, probability, selection


HEADLINE = ("persistence", "decision_hurdle", "old_hurdle", "mixture_mean", "direct", "residual")
METRICS = ("esa_loss", "f2", "recall", "precision", "high_mse", "mae", "nonfloor_mae", "tp", "fn")


def archive_digest(arrays):
    hashes = {name: array_digest(value) for name, value in sorted(arrays.items())}
    joined = "".join(f"{name}={digest};" for name, digest in hashes.items())
    return hashes, hashlib.sha256(joined.encode()).hexdigest()


def run_dataset(label, frame, manifest, cfg, transfer=None, variant=DEFAULT_VARIANT, n_jobs=1):
    """Fit one run; return its archives (arrays by split) and a compact report."""
    from fmts_review import interval_summary, validate_split

    validate_split(frame, manifest)
    parts = {name: frame[frame.event_id.isin(ids)].copy() for name, ids in manifest.items()}
    if transfer is not None:
        parts["official"] = transfer
    predictions, raw, probability, selection = fit_systems(parts, cfg, variant, n_jobs)
    cal_y = parts["calibration"].y.to_numpy()
    archives, report = {}, {"selection": selection, "split_counts": {}, "archives": {}}
    for name in ("test", "official"):
        if name not in parts:
            continue
        y = parts[name].y.to_numpy()
        arrays = {
            "event_id": parts[name].event_id.to_numpy(),
            "y": y,
            "raw_floor_probability": raw[name],
            "calibrated_floor_probability": probability[name],
        }
        for model, pred in predictions[name].items():
            _summary, sets, q = interval_summary(
                y, pred, cal_y, predictions["calibration"][model], cfg
            )
            arrays[model] = pred
            arrays[model + "_marginal_covered"] = np.abs(y - pred) <= q
            for key, value in sets.items():
                arrays[model + "_set_" + key] = value
        hashes, digest = archive_digest(arrays)
        archives[f"{label}_{name}"] = arrays
        report["split_counts"][name] = len(y)
        report["archives"][f"{label}_{name}"] = {
            "archive_sha256": digest,
            "array_sha256": hashes,
            "metrics": {
                model: {k: point_report(y, predictions[name][model], cfg)[k] for k in METRICS}
                for model in HEADLINE
            },
        }
    return archives, report
