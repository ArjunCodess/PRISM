"""Blocked stress tests and a conditional choice between the guarded and direct forecasts.

``--stage fit`` refits the frozen round 1 systems on each split and saves forecasts.
``--stage report`` fits the selector on the saved selection rows and scores the test rows.
The fit stage withholds every outcome outside training and guard validation from the models.
"""

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from atom_shift import conditional_mae
from constants import HIGH_RISK_THRESHOLD
from fmts_remedies import (
    atom_mask,
    categories,
    mondrian_quantiles,
    point_report,
    prediction_set,
    set_covered,
)

ROOT = Path(__file__).resolve().parents[2]
ARRAYS = ROOT / "ml/artifacts/selector"
SHIPPED = ROOT / "ml/artifacts/fmts_review"
CONFIG = ROOT / "experiments/selector_config.json"
OUTPUT = ROOT / "experiments/selector.json"

BASELINES = ("persistence", "guarded", "direct", "safeguarded_direct", "last_atom_rule")
# Same rule and same number of candidates as the hard selector, but the score is read directly
# from the last pre-cutoff message, so no classifier is needed.
CHEAP = ("last_atom_selector", "scaling_selector")
FITTED = (
    "global_selection",
    "constant_blend",
    "hard_selector",
    "plug_in_selector",
    "propensity_blend",
    *CHEAP,
)
POLICIES = BASELINES + FITTED
SAFEGUARDED = ("guarded", "safeguarded_direct", "last_atom_rule", *FITTED)
# Simplest first, so that a tie on V2 keeps the earlier entry.
GLOBAL_CANDIDATES = ("persistence", "guarded", "safeguarded_direct")
# Saved column, then the round 1 array it must equal on the original redraws.
FIELDS = {
    "event_id": "event_id",
    "y": "y",
    "persistence": "persistence",
    "guarded": "decision_hurdle",
    "direct": "direct",
    "raw_probability": "raw_floor_probability",
    "atom_probability": "calibrated_floor_probability",
}
SAVED = (*FIELDS, "scaling")
SAVED_PARTS = ("selector", "calibration", "test", "official")


def read_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return cfg, json.loads((ROOT / cfg["base_config"]).read_text(encoding="utf-8"))


def config_digest(*configs):
    """Hash parsed content, so line endings and key order do not matter."""
    return hashlib.sha256(json.dumps(configs, sort_keys=True).encode()).hexdigest()


# Splits. None of these functions takes an outcome.


def id_blocks(event_ids, rotation, cfg):
    ids = np.sort(np.asarray(event_ids))
    if np.unique(ids).size != ids.size:
        raise ValueError("event IDs must be unique")
    blocks = np.array_split(ids, cfg["blocks"])
    order = np.roll(np.arange(cfg["blocks"]), -rotation * cfg["test"])
    parts, start = {}, 0
    for name, key in (
        ("test", "test"),
        ("calibration", "calibration"),
        ("validation", "guard_validation"),
        ("selector", "selector"),
    ):
        parts[name] = np.concatenate([blocks[i] for i in order[start : start + cfg[key]]])
        start += cfg[key]
    parts["train"] = np.concatenate([blocks[i] for i in order[start:]])
    return parts


def flux_blocks(event_ids, flux, direction, cfg):
    """Cut on pre-cutoff F10. Equal values stay together and missing values go to training."""
    ids, flux = np.asarray(event_ids), np.asarray(flux, dtype=float)
    known = np.isfinite(flux)
    signed = flux[known] if direction == "low_to_high" else -flux[known]
    _, inverse, counts = np.unique(signed, return_inverse=True, return_counts=True)
    midpoint = (~known).sum() + np.cumsum(counts) - counts / 2
    names = ("train", "validation", "selector", "calibration", "test")
    cuts = np.cumsum([cfg["shares"][name] for name in names])[:-1]
    group = np.searchsorted(cuts, midpoint / ids.size, side="right")
    index = np.zeros(ids.size, dtype=int)
    index[known] = group[inverse]
    return {name: np.sort(ids[index == i]) for i, name in enumerate(names)}


def check_partition(event_ids, parts):
    joined = np.concatenate(list(parts.values()))
    if np.unique(joined).size != joined.size:
        raise ValueError("event leakage between blocks")
    if set(joined.tolist()) != set(np.asarray(event_ids).tolist()):
        raise ValueError("blocks must cover every eligible event")
    if any(ids.size == 0 for ids in parts.values()):
        raise ValueError("empty block")


# Pre-cutoff feature ablation.


def implied_risk(max_risk, scaling):
    """Risk implied by the reported maximum risk and the covariance scale that attains it."""
    max_risk, scaling = np.asarray(max_risk, dtype=float), np.asarray(scaling, dtype=float)
    k = np.where(scaling > 0, scaling, np.nan)
    return max_risk + np.log10(k) + (1 - k) / np.log(10)


def add_implied_risk(frame, floor=-30.0):
    """Reads the last pre-cutoff message only, through columns already in the feature table."""
    implied = implied_risk(frame["max_risk_estimate"], frame["max_risk_scaling"])
    return frame.assign(implied_risk=implied, implied_margin=np.maximum(floor - implied, 0.0))


# Policies. Only the fitting functions take outcomes, and they are given V2 only.


def safeguard(rows):
    highest = np.maximum.reduce([rows["persistence"], rows["guarded"], rows["direct"]])
    return highest >= HIGH_RISK_THRESHOLD


def guard(rows, forecast):
    return np.where(safeguard(rows), rows["guarded"], forecast)


def choose(rows, score, threshold):
    """Direct where the score reaches the threshold; ``None`` means never."""
    if threshold is None:
        return rows["guarded"].copy()
    return guard(rows, np.where(score >= threshold, rows["direct"], rows["guarded"]))


def blend(rows, weight):
    return guard(rows, weight * rows["direct"] + (1 - weight) * rows["guarded"])


def candidate(rows, name):
    return guard(rows, rows["direct" if name == "safeguarded_direct" else name])


def mae(y, forecast):
    return float(np.mean(np.abs(y - forecast)))


def simplest_best(options, y, forecast):
    """Lowest MAE; the first option wins a tie."""
    return min(options, key=lambda option: mae(y, forecast(option)))


def fit_threshold(rows, score, y, thresholds):
    return simplest_best([None, *thresholds], y, lambda t: choose(rows, score, t))


def last_atom(rows):
    """One where the last pre-cutoff message already reports the atom."""
    return atom_mask(rows["persistence"]).astype(float)


def scaling_thresholds(rows, levels):
    """V2 quantiles of the released scaling, so the grid is as fine as the probability grid."""
    grid = np.quantile(rows["scaling"], levels)
    # Level zero means "always", also for test rows below the smallest V2 value.
    return [0.0 if level == 0 else float(value) for level, value in zip(levels, grid, strict=True)]


def crossover_threshold(rows, y):
    """Atom mass at which guarded and safeguarded direct have equal V2 MAE."""
    forecasts = (rows["guarded"], candidate(rows, "safeguarded_direct"))
    errors = np.abs(y[:, None] - np.column_stack(forecasts))
    atom, non_atom = conditional_mae(errors, atom_mask(y))
    gain, loss = atom[0] - atom[1], non_atom[1] - non_atom[0]
    if gain > 0 and loss > 0:
        return float(loss / (gain + loss))
    # No threshold rule follows from the gaps, so keep the better of the two endpoints.
    return fit_threshold(rows, rows["atom_probability"], y, [0.0])


def fit_policies(rows, y, cfg):
    p = rows["atom_probability"]
    return {
        "global_selection": simplest_best(GLOBAL_CANDIDATES, y, lambda n: candidate(rows, n)),
        "constant_blend": simplest_best(cfg["blend_weights"], y, lambda w: blend(rows, w)),
        "hard_selector": fit_threshold(rows, p, y, cfg["thresholds"]),
        "plug_in_selector": crossover_threshold(rows, y),
        "propensity_blend": simplest_best(cfg["propensity_powers"], y, lambda g: blend(rows, p**g)),
        "last_atom_selector": fit_threshold(rows, last_atom(rows), y, cfg["last_atom_thresholds"]),
        "scaling_selector": fit_threshold(
            rows, rows["scaling"], y, scaling_thresholds(rows, cfg["thresholds"])
        ),
    }


def selector_scores(rows):
    return {
        "hard_selector": rows["atom_probability"],
        "plug_in_selector": rows["atom_probability"],
        "last_atom_selector": last_atom(rows),
        "scaling_selector": rows["scaling"],
    }


def apply_policies(rows, choices):
    """Takes no outcome."""
    return {
        "persistence": rows["persistence"],
        "guarded": rows["guarded"],
        "direct": rows["direct"],
        "safeguarded_direct": candidate(rows, "safeguarded_direct"),
        "last_atom_rule": choose(rows, last_atom(rows), 1.0),
        "global_selection": candidate(rows, choices["global_selection"]),
        "constant_blend": blend(rows, choices["constant_blend"]),
        "propensity_blend": blend(rows, rows["atom_probability"] ** choices["propensity_blend"]),
        **{name: choose(rows, s, choices[name]) for name, s in selector_scores(rows).items()},
    }


# Evaluation.


def resample(strata, draws, seed):
    """Event counts for paired resamples, drawn separately inside each stratum."""
    rng = np.random.default_rng(seed)
    return [rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float) for n in strata]


def paired_contrast(first, second, y, weights):
    """MAE of ``first`` minus ``second`` with percentile intervals. Rows follow the strata."""
    difference = np.abs(y - first) - np.abs(y - second)
    atom = atom_mask(y)
    bounds = np.cumsum([0, *(w.shape[1] for w in weights)])
    result = {}
    for name, mask in (("mae", np.ones(y.size, bool)), ("atom_mae", atom), ("non_atom_mae", ~atom)):
        total = count = 0.0
        for start, end, weight in zip(bounds[:-1], bounds[1:], weights, strict=True):
            total = total + weight @ (difference * mask)[start:end]
            count = count + weight @ mask[start:end].astype(float)
        valid = count > 0
        draws = total[valid] / count[valid]
        result[name] = {
            "difference": float(difference[mask].mean()) if mask.any() else None,
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if valid.any() else None,
            "undefined_draws": int((~valid).sum()),
        }
    return result


def score(y, forecast, base):
    row = point_report(y, forecast, base)
    return {
        "mae": row["mae"],
        "atom_mae": row["floor_mae"],
        "non_atom_mae": row["nonfloor_mae"],
        **{k: row[k] for k in ("esa_loss", "recall", "precision", "tp", "fp", "fn")},
        "unreviewed_cost": row["decision_cost"],
    }


def share(mask):
    count, total = int(np.sum(mask)), int(np.size(mask))
    return {"count": count, "of": total, "share": count / total if total else None}


def pooled_share(rows):
    count, total = (sum(row[key] for row in rows) for key in ("count", "of"))
    return {"count": count, "of": total, "share": count / total if total else None}


def coverage(y, forecast, cal_y, cal_forecast, base):
    quantiles = mondrian_quantiles(cal_y, cal_forecast, base)
    sets = prediction_set(forecast, quantiles, base)
    covered = set_covered(y, sets, base)
    group = categories(y, base["floor"], base["high_threshold"])
    names = ("atom", "non_atom_low", "high")
    masks = {"all": np.ones(y.size, bool), **{name: group == g for g, name in enumerate(names)}}
    return {
        "coverage": {name: share(covered[mask]) for name, mask in masks.items()},
        "review": share(sets["review"]),
        # A null radius is infinite: the category has too few calibration events.
        "calibration_radius": {
            name: quantiles[str(g)]["q"] if np.isfinite(quantiles[str(g)]["q"]) else None
            for g, name in enumerate(names)
        },
    }


def brier(y, probability):
    return float(np.mean((probability - atom_mask(y)) ** 2))


def describe(y):
    return {
        "events": int(y.size),
        "atom_mass": float(atom_mask(y).mean()),
        "high_events": int((y >= HIGH_RISK_THRESHOLD).sum()),
    }


def shuffle_draws(test, choices, cfg):
    """Hard selector forecasts with the probability permuted inside this one test block."""
    rng = np.random.default_rng(cfg["seed"])
    return [
        choose(test, rng.permutation(test["atom_probability"]), choices["hard_selector"])
        for _ in range(cfg["shuffles"])
    ]


def score_ablations(selection, test, choices, cfg):
    """Hard selector with the calibrated probability replaced."""
    y2, y = selection["y"], test["y"]
    raw = fit_threshold(selection, selection["raw_probability"], y2, cfg["thresholds"])
    truth = fit_threshold(selection, atom_mask(y2).astype(float), y2, cfg["thresholds"])
    shuffled = shuffle_draws(test, choices, cfg)
    values = [mae(y, forecast) for forecast in shuffled]
    forecasts = {
        "uncalibrated_probability": choose(test, test["raw_probability"], raw),
        "shuffled_probability": shuffled[0],
        "true_atom_label": choose(test, atom_mask(y).astype(float), truth),
    }
    detail = {
        "uncalibrated_probability": {"threshold": raw},
        "shuffled_probability": {
            "threshold": choices["hard_selector"],
            "repeats": len(values),
            "mean_mae": float(np.mean(values)),
            "range": [min(values), max(values)],
        },
        "true_atom_label": {"threshold": truth, "deployable": False},
    }
    return forecasts, detail


def evaluate(parts, base, cfg, target="test"):
    """Fit on ``selector`` rows, then score ``target`` rows."""
    selection, cal, test = parts["selector"], parts["calibration"], parts[target]
    choices = fit_policies(selection, selection["y"], cfg)
    forecasts, calibration, fitted = (
        apply_policies(rows, choices) for rows in (test, cal, selection)
    )
    y = test["y"]
    for name in SAFEGUARDED:
        if not np.array_equal(
            forecasts[name] >= HIGH_RISK_THRESHOLD, test["guarded"] >= HIGH_RISK_THRESHOLD
        ):
            raise ValueError(f"{name} changed a high call")
    ablations, detail = score_ablations(selection, test, choices, cfg)
    weights = resample([y.size], cfg["bootstrap"], cfg["seed"])

    def picks_direct(values, threshold):
        chosen = np.zeros(y.size, bool) if threshold is None else values >= threshold
        return share(chosen & ~safeguard(test))

    report = {
        "test": describe(y),
        "selection": describe(selection["y"]),
        "calibration": describe(cal["y"]),
        "choices": choices,
        "safeguarded_share": share(safeguard(test)),
        "direct_share": {
            name: picks_direct(values, choices[name])
            for name, values in selector_scores(test).items()
        },
        "atom_brier": {
            "calibrated": brier(y, test["atom_probability"]),
            "uncalibrated": brier(y, test["raw_probability"]),
            "constant_selection_rate": brier(y, atom_mask(selection["y"]).mean()),
        },
        "policies": {
            name: {
                "selection_mae": mae(selection["y"], fitted[name]),
                **score(y, forecast, base),
                **coverage(y, forecast, cal["y"], calibration[name], base),
            }
            for name, forecast in forecasts.items()
        },
        "ablations": {
            name: {**detail[name], **score(y, forecast, base)}
            for name, forecast in ablations.items()
        },
        "hard_selector_minus": {
            name: paired_contrast(forecasts["hard_selector"], forecasts[name], y, weights)
            for name in POLICIES
            if name != "hard_selector"
        },
    }
    return report, {**forecasts, **ablations}


def decide(contrasts, rule):
    beats = {}
    for name in rule["required_baselines"]:
        interval = contrasts[name]["mae"]["ci95"]
        beats[name] = interval is not None and interval[1] < 0
    interval = contrasts[rule["non_atom_baseline"]]["non_atom_mae"]["ci95"]
    worse = interval is not None and interval[0] > 0
    claim = all(beats.values()) and not worse
    return {
        "rule": rule["text"],
        "interval_below_zero": beats,
        "non_atom_mae_shown_worse": worse,
        "improvement_claimed": claim,
        "conclusion": "improvement under the fixed rule" if claim else "no demonstrated advantage",
    }


def pool(runs, forecasts, targets, base, cfg):
    """Score the disjoint test blocks together. Fits share training events across rotations."""
    strata = [y.size for y in targets]
    y = np.concatenate(targets)
    joined = {name: np.concatenate([f[name] for f in forecasts]) for name in forecasts[0]}
    weights = resample(strata, cfg["bootstrap"], cfg["seed"])
    rule = cfg["decision_rule"]
    challenger, primary = rule["challenger"], rule["primary_baseline"]
    contrasts = {
        first: {
            second: paired_contrast(joined[first], joined[second], y, weights)
            for second in (*BASELINES, "global_selection", "constant_blend", *CHEAP)
            if second != first
        }
        for first in ("hard_selector", "plug_in_selector", "propensity_blend", *CHEAP)
    }
    report = {
        "test": describe(y),
        "policies": {
            name: {
                **score(y, joined[name], base),
                "coverage": {
                    group: pooled_share([run["policies"][name]["coverage"][group] for run in runs])
                    for group in ("all", "atom", "non_atom_low", "high")
                },
                "review": pooled_share([run["policies"][name]["review"] for run in runs]),
            }
            for name in POLICIES
        },
        "direct_share": {
            name: pooled_share([run["direct_share"][name] for run in runs])
            for name in runs[0]["direct_share"]
        },
        "ablations": {
            name: {
                **score(y, joined[name], base),
                "hard_selector_minus": paired_contrast(
                    joined[challenger], joined[name], y, weights
                ),
            }
            for name in joined
            if name not in POLICIES
        },
        "atom_brier": {
            name: float(np.average([run["atom_brier"][name] for run in runs], weights=strata))
            for name in runs[0]["atom_brier"]
        },
        "primary_contrast": {
            "contrast": f"{challenger} minus {primary}",
            **contrasts[challenger][primary]["mae"],
            "by_rotation": [
                run["hard_selector_minus"][primary]["mae"]["difference"] for run in runs
            ],
        },
        "decision": decide(contrasts[challenger], rule),
        # Outside the fixed rule: does the fitted classifier add anything to released fields?
        "interval_below_zero_against_cheap_selectors": {
            name: contrasts[challenger][name]["mae"]["ci95"][1] < 0
            for name in ("last_atom_rule", *CHEAP)
        },
        "contrasts": contrasts,
    }
    return report, joined, y, weights


def pooled_shuffle(folds, hard, cfg):
    """All shuffle repeats scored on the pooled test blocks.

    ``folds`` holds each block's test rows and fitted choices. Repeat ``k`` permutes the probability
    inside every block with that block's k-th permutation and only then pools, so no probability
    moves between blocks. ``hard`` is the pooled hard selector forecast in the same row order.
    Only the shuffled contrast is described: no interval and no count of repeats that win.
    """
    y = np.concatenate([rows["y"] for rows, _ in folds])
    errors = np.concatenate(
        [
            np.abs(rows["y"] - np.array(shuffle_draws(rows, choices, cfg)))
            for rows, choices in folds
        ],
        axis=1,
    )
    values = errors.mean(axis=1)
    hard_mae = mae(y, hard)
    contrast = hard_mae - values
    return {
        "repeats": int(values.size),
        "permutation": "probability permuted within each rotation's test block, then pooled",
        "first_repeat_mae": float(values[0]),
        "mean_mae": float(values.mean()),
        "range": [float(values.min()), float(values.max())],
        "hard_selector_mae": hard_mae,
        "hard_selector_minus_shuffled": {
            "mean": float(contrast.mean()),
            "range": [float(contrast.min()), float(contrast.max())],
        },
    }


# Event-ID order diagnostics. They take the saved arrays and no model.


def average_ranks(values):
    """Ranks from 1 with tied values sharing their average rank."""
    _, inverse, counts = np.unique(
        np.asarray(values, dtype=float), return_inverse=True, return_counts=True
    )
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def pearson(first, second):
    """``None`` where fewer than two points or no spread in either variable."""
    if first.size < 2:
        return None
    first, second = first - first.mean(), second - second.mean()
    scale = np.sqrt((first @ first) * (second @ second))
    return float(first @ second / scale) if scale > 0 else None


def trend_statistic(ranks):
    """Rank correlation of the known values with their position in event-ID order."""
    known = ranks[np.isfinite(ranks)]
    return pearson(np.arange(1.0, known.size + 1), known)


def lag_statistic(ranks):
    """Rank correlation of ID-order neighbours. A missing value breaks its pairs, not the order."""
    pair = np.isfinite(ranks[:-1]) & np.isfinite(ranks[1:])
    return pearson(ranks[:-1][pair], ranks[1:][pair])


def permutation_p(statistic, ranks, draws, seed):
    """Two-sided, with the add-one rule. Known values move among known positions only."""
    observed = statistic(ranks)
    if observed is None:
        return None
    rng = np.random.default_rng(seed)
    known = np.isfinite(ranks)
    shuffled, hits = ranks.copy(), 0
    for _ in range(draws):
        shuffled[known] = rng.permutation(ranks[known])
        value = statistic(shuffled)
        hits += value is not None and abs(value) >= abs(observed) - 1e-12
    return (1 + hits) / (1 + draws)


def order_diagnostics(event_id, columns, cfg):
    """Spearman correlation with event-ID order and the lag-1 rank correlation in that order.

    Rows are sorted by event ID first. Missing values (NaN) are left out of every pair and ties
    take average ranks. The permutation reference keeps the missing positions where they are.
    """
    order = np.argsort(event_id, kind="stable")
    ids = np.asarray(event_id)[order]
    if np.unique(ids).size != ids.size:
        raise ValueError("event IDs must be unique")
    draws, seed = cfg["bootstrap"], cfg["seed"]
    result = {}
    for name, values in columns.items():
        values = np.asarray(values, dtype=float)[order]
        known = np.isfinite(values)
        ranks = np.full(values.size, np.nan)
        ranks[known] = average_ranks(values[known])
        pair = known[:-1] & known[1:]
        result[name] = {
            "events": int(values.size),
            "missing": int((~known).sum()),
            "distinct_values": int(np.unique(values[known]).size),
            "spearman_with_id": {
                "rho": trend_statistic(ranks),
                "permutation_p": permutation_p(trend_statistic, ranks, draws, seed),
            },
            "lag1_in_id_order": {
                "pairs": int(pair.sum()),
                "rho": lag_statistic(ranks),
                "permutation_p": permutation_p(lag_statistic, ranks, draws, seed),
            },
        }
    return {
        "events": int(ids.size),
        "id_range": [int(ids[0]), int(ids[-1])],
        "consecutive_id_pairs": share(np.diff(ids) == 1),
        "permutations": draws,
        "seed": seed,
        "variables": result,
    }


# Storage.


def pack(parts):
    """One table per run: a part index beside the saved columns."""
    present = [name for name in SAVED_PARTS if name in parts]
    index = [
        np.full(len(parts[name]["y"]), SAVED_PARTS.index(name), dtype=np.int8) for name in present
    ]
    return {
        "part": np.concatenate(index),
        **{
            field: np.concatenate([np.asarray(parts[name][field]) for name in present])
            for field in SAVED
        },
    }


def unpack(table):
    parts = {}
    for i, name in enumerate(SAVED_PARTS):
        chosen = table["part"] == i
        if not chosen.any():
            continue
        # Blends run in double precision, as they do for the guarded forecast.
        parts[name] = {
            field: table[field][chosen]
            if field == "event_id"
            else table[field][chosen].astype(float)
            for field in SAVED
        }
        if not all(np.isfinite(column).all() for column in parts[name].values()):
            raise ValueError(f"{name}: saved values must be finite")
    return parts


def render(value, indent=0, width=100):
    """JSON with every container that fits on one line kept there."""
    line = json.dumps(value, allow_nan=False)
    if not isinstance(value, (dict, list)) or indent + len(line) <= width:
        return line
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(value, dict):
        items = [f"{json.dumps(k)}: {render(v, indent + 1, width)}" for k, v in value.items()]
    else:
        items = [render(v, indent + 1, width) for v in value]
    opening, closing = "{}" if isinstance(value, dict) else "[]"
    return f"{opening}\n{inner}" + f",\n{inner}".join(items) + f"\n{pad}{closing}"


def run_names(cfg):
    names = [f"id_rotation{r}" for r in range(cfg["id_blocks"]["rotations"])]
    return names + [f"flux_{d}" for d in cfg["flux_blocks"]["directions"]]


def blocks_for(name, event_ids, flux, cfg):
    if name.startswith("id_rotation"):
        parts = id_blocks(event_ids, int(name.removeprefix("id_rotation")), cfg["id_blocks"])
    else:
        parts = flux_blocks(event_ids, flux, name.removeprefix("flux_"), cfg["flux_blocks"])
    check_partition(event_ids, parts)
    # The fit saves rows in source order, including across a wrapped ID block.
    return {part: event_ids[np.isin(event_ids, members)] for part, members in parts.items()}


def check_shipped(parts, seed):
    """On the original redraws every saved column must equal the round 1 array exactly."""
    for name in ("test", "official"):
        if name not in parts:
            continue
        with np.load(SHIPPED / f"esa_seed{seed}_{name}_predictions.npz") as shipped:
            for ours, theirs in FIELDS.items():
                if not np.array_equal(parts[name][ours], shipped[theirs]):
                    raise ValueError(f"seed {seed} {name}: {ours} differs from the shipped array")


# Fit stage. Imports that need the raw data or XGBoost stay local so the report runs without them.


def withhold(parts, allowed):
    """Blank the outcomes the models must not use, so reading one gives NaN, not leakage."""
    return {
        name: frame if name in allowed else frame.assign(y=np.nan) for name, frame in parts.items()
    }


def fit_run(parts, base):
    from fmts_review import fit_systems

    predictions, raw, probability, selection = fit_systems(
        withhold(parts, ("train", "validation")), base
    )
    rows = {
        name: {
            "event_id": frame.event_id.to_numpy(),
            "y": frame.y.to_numpy(),
            "persistence": predictions[name]["persistence"],
            "guarded": predictions[name]["decision_hurdle"],
            "direct": predictions[name]["direct"],
            "raw_probability": raw[name],
            "atom_probability": probability[name],
            "scaling": frame.max_risk_scaling.to_numpy(),
        }
        for name, frame in parts.items()
    }
    sigmoid = [selection["sigmoid_coefficient"][0][0], selection["sigmoid_intercept"][0]]
    fitted = {
        "guarded_parameters": np.array(selection["decision_parameters"], dtype=float),
        "sigmoid": np.array(sigmoid),
        "features": np.array(selection["features"]),
    }
    return rows, fitted


def load_frames():
    from build_events import build_event_histories
    from features import build_feature_table
    from ingest import (
        attach_official_test_labels,
        load_esa_training,
        load_official_test,
        load_official_test_labels,
        realistic_training_events,
    )
    from validate import validate_cdm_frame

    raw = ROOT / "data/raw"
    frame = build_feature_table(
        build_event_histories(validate_cdm_frame(realistic_training_events(load_esa_training(raw))))
    )
    histories = build_event_histories(
        validate_cdm_frame(load_official_test(raw)), require_later_target=False
    )
    official = attach_official_test_labels(
        build_feature_table(histories), load_official_test_labels(raw)
    )
    return frame, official


def check_raw_inputs():
    from fmts_review import sha

    recorded = json.loads((SHIPPED / "input_provenance.json").read_text(encoding="utf-8"))
    for name, digest in recorded.items():
        if sha(ROOT / "data/raw" / name) != digest:
            raise ValueError(f"raw input differs from round 1: {name}")
    return recorded


def fit_stage(cfg, base):
    import pandas as pd
    import scipy
    import sklearn
    import xgboost
    from split import grouped_splits

    runtime = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "config_sha256": config_digest(cfg, base),
        "raw_sha256": check_raw_inputs(),
    }
    frame, official = load_frames()
    ids, flux = frame.event_id.to_numpy(), frame[cfg["flux_blocks"]["column"]].to_numpy()
    ARRAYS.mkdir(parents=True, exist_ok=True)
    (ARRAYS / "events.npz").unlink(missing_ok=True)

    def take(source, wanted):
        return source[source.event_id.isin(wanted)].copy()

    tables = {"": frame, "_implied": add_implied_risk(frame, base["floor"])}

    def fit_blocks(name, suffix):
        blocks = blocks_for(name, ids, flux, cfg)
        parts = {part: take(tables[suffix], wanted) for part, wanted in blocks.items()}
        rows, fitted = fit_run(parts, {**base, "seed": cfg["seed"]})
        np.savez_compressed(ARRAYS / f"{name}{suffix}.npz", **pack(rows), **fitted)
        print(f"fitted {name}{suffix}", flush=True)

    def fit_redraw(seed):
        split = grouped_splits(frame, seed)
        parts = {
            "train": take(frame, split.train_ids),
            "validation": take(frame, split.validation_ids),
            "calibration": take(frame, split.calibration_ids),
            "test": take(frame, split.test_ids),
        }
        if seed == cfg["official_seed"]:
            parts["official"] = official
        rows, fitted = fit_run(parts, {**base, "seed": seed})
        check_shipped(rows, seed)
        rows["selector"] = rows.pop("validation")
        np.savez_compressed(ARRAYS / f"redraw_seed{seed}.npz", **pack(rows), **fitted)
        print(f"fitted redraw_seed{seed}: equals the shipped arrays", flush=True)

    # Each fit has its own fixed seed and thread count, so running three at once changes nothing.
    with ThreadPoolExecutor(3) as workers:
        jobs = [workers.submit(fit_blocks, n, s) for s in tables for n in run_names(cfg)]
        jobs += [workers.submit(fit_redraw, seed) for seed in cfg["redraw_seeds"]]
        for job in jobs:
            job.result()
    # Removed first and written last, so an interrupted fit cannot reach the report stage.
    np.savez_compressed(
        ARRAYS / "events.npz",
        event_id=ids,
        flux=flux,
        runtime=np.array(json.dumps(runtime, sort_keys=True)),
    )


# Report stage.


def load_run(name, blocks=None):
    with np.load(ARRAYS / f"{name}.npz", allow_pickle=False) as data:
        table = {key: data[key] for key in data.files}
    parts = unpack(table)
    if blocks is not None:
        expected = {part for part in SAVED_PARTS if part in blocks}
        if parts.keys() != expected:
            raise ValueError(f"{name}: saved parts differ from the recomputed blocks")
        for part, rows in parts.items():
            if not np.array_equal(rows["event_id"], blocks[part]):
                raise ValueError(f"{name}: saved {part} event IDs differ from the block order")
    threshold, weight, keep_high = table["guarded_parameters"].tolist()
    slope, intercept = table["sigmoid"].tolist()
    return parts, {
        "guarded_threshold": threshold,
        "guarded_weight": weight,
        "guarded_keeps_persistence_high": bool(keep_high),
        "sigmoid_slope": slope,
        "sigmoid_intercept": intercept,
        "features": int(table["features"].size),
    }


def flux_range(ids, flux, blocks):
    result = {}
    for part, wanted in blocks.items():
        values = flux[np.isin(ids, wanted)]
        known = values[np.isfinite(values)]
        result[part] = {
            "events": int(values.size),
            "missing": int(values.size - known.size),
            "range": [float(known.min()), float(known.max())],
        }
    return result


def rounded(value):
    """Ten decimals: enough for any claim, coarse enough to hide last-bit platform noise."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return round(value, 10) + 0.0 if isinstance(value, float) else value


def brief(run):
    """The ablation runs keep fitted choices and errors. The rest recomputes from the arrays."""
    return {
        **{key: run[key] for key in ("fitted", "choices", "atom_brier")},
        "policies": {
            name: {key: row[key] for key in ("mae", "atom_mae", "non_atom_mae")}
            for name, row in run["policies"].items()
        },
    }


def build_report(cfg, base):
    with np.load(ARRAYS / "events.npz", allow_pickle=False) as data:
        ids, flux, runtime = data["event_id"], data["flux"], json.loads(str(data["runtime"]))
    if runtime["config_sha256"] != config_digest(cfg, base):
        raise ValueError("the saved arrays were fitted with a different configuration")

    results, forecasts, targets, test_rows = {}, {}, {}, {}
    for name in run_names(cfg):
        blocks = blocks_for(name, ids, flux, cfg)
        for run in (name, name + "_implied"):
            parts, fitted = load_run(run, blocks)
            if run == name:
                plain_parts = parts
            else:
                for part, rows in parts.items():
                    if not np.array_equal(rows["y"], plain_parts[part]["y"]):
                        raise ValueError(f"{run}: saved {part} targets differ from {name}")
            report, forecasts[run] = evaluate(parts, base, cfg)
            results[run] = {
                "blocks": {part: int(value.size) for part, value in blocks.items()},
                "fitted": fitted,
                **report,
            }
            if name.startswith("flux_"):
                results[run]["flux"] = flux_range(ids, flux, blocks)
            targets[run] = parts["test"]["y"]
            test_rows[run] = parts["test"]

    rotations = [name for name in run_names(cfg) if name.startswith("id_rotation")]
    pooled, joined, y, weights = pool(
        [results[n] for n in rotations],
        [forecasts[n] for n in rotations],
        [targets[n] for n in rotations],
        base,
        cfg,
    )
    if y.size != ids.size:
        raise ValueError("the ID test blocks must score every eligible event once")
    shuffle = pooled_shuffle(
        [(test_rows[n], results[n]["choices"]) for n in rotations], joined["hard_selector"], cfg
    )
    retained = pooled["ablations"]["shuffled_probability"]["mae"]
    if abs(shuffle["first_repeat_mae"] - retained) > 1e-12:
        raise ValueError("the first pooled shuffle differs from the retained comparison")
    order = np.concatenate([test_rows[n]["event_id"] for n in rotations])
    if not np.array_equal(np.sort(order), np.sort(ids)):
        raise ValueError("the ID test blocks must cover the saved event IDs")
    # Both columns are looked up by event ID, so the order of the saved rows does not matter.
    flux_by_id = flux[np.argsort(ids)][np.searchsorted(np.sort(ids), order)]
    diagnostics = order_diagnostics(order, {"target": y, "f10": flux_by_id}, cfg)
    implied, joined_implied, *_ = pool(
        [results[n + "_implied"] for n in rotations],
        [forecasts[n + "_implied"] for n in rotations],
        [targets[n + "_implied"] for n in rotations],
        base,
        cfg,
    )
    refitted = [name for name in POLICIES if name != "persistence"]
    ablation = {
        "id_blocks": {
            "with_minus_without": {
                name: {
                    **paired_contrast(joined_implied[name], joined[name], y, weights),
                    "mae_by_rotation": [
                        results[n + "_implied"]["policies"][name]["mae"]
                        - results[n]["policies"][name]["mae"]
                        for n in rotations
                    ],
                }
                for name in refitted
            },
            "pooled_with_implied_risk": implied,
        },
        "flux_blocks_with_minus_without": {},
        "runs": {name: brief(results[name + "_implied"]) for name in run_names(cfg)},
    }
    for direction in cfg["flux_blocks"]["directions"]:
        name = f"flux_{direction}"
        y = targets[name]
        weights = resample([y.size], cfg["bootstrap"], cfg["seed"])
        ablation["flux_blocks_with_minus_without"][direction] = {
            policy: paired_contrast(
                forecasts[name + "_implied"][policy], forecasts[name][policy], y, weights
            )
            for policy in refitted
        }

    redraws, official = {}, None
    for seed in cfg["redraw_seeds"]:
        parts, fitted = load_run(f"redraw_seed{seed}")
        check_shipped(parts, seed)
        redraws[str(seed)] = {"fitted": fitted, **evaluate(parts, base, cfg)[0]}
        if "official" in parts:
            official = {"fitted": fitted, **evaluate(parts, base, cfg, "official")[0]}

    return rounded(
        {
            "interpretation": (
                "Exploratory stress test of a rule that picks the direct or the guarded forecast "
                "from a predicted atom probability. The target is the last reported risk, not a "
                "collision outcome."
            ),
            "limits": [
                "All local and official labels were examined before this analysis.",
                "Features, model settings and policy grids come from round 1, which used these "
                "events. The blocks are held out from fitting, not from earlier design choices.",
                "Event-ID blocks test arbitrary partitions of the release. They do not establish "
                "chronology or independence between blocks. The ID-order diagnostics describe the "
                "saved target and F10 only and cannot show that events are unrelated.",
                "The five ID test blocks are disjoint but their training sets overlap. Pooled "
                "intervals resample events with the fits held fixed and do not treat the "
                "rotations as independent replicates.",
                "Flux blocks are a covariate shift in F10, not chronology, and F10 is not mapped "
                "to dates. The two directions are reported separately.",
                "Coverage assumes that calibration and test events are exchangeable. Flux blocks "
                "break that assumption on purpose.",
                "Redraws overlap. They and the official transfer reuse one validation set for "
                "the sigmoid, the guarded policy and the selector, and they are descriptive.",
                "The release has no object-pair IDs, so dependence between events that share an "
                "object cannot be removed.",
                "Secondary intervals are not adjusted for multiple comparisons.",
            ],
            "method": {
                "safeguard": (
                    "Where persistence, guarded or direct is at least -6, every safeguarded "
                    "policy keeps the guarded forecast. High calls, ESA loss, recall and "
                    "unreviewed cost therefore equal the guarded policy's by construction."
                ),
                "safeguarded_policies": list(SAFEGUARDED),
                "global_selection": (
                    "Lowest V2 MAE among persistence, guarded and direct, each with the safeguard."
                ),
                "cheap_selectors": (
                    "The hard selector's rule with a released score. last_atom_selector uses "
                    "whether the last pre-cutoff report is -30. scaling_selector uses "
                    "max_risk_scaling in that message, with V2 quantiles as thresholds. A fitted "
                    "threshold of 0 means always direct. last_atom_rule fits nothing: direct only "
                    "if that report is -30. These were added to the plan's policies and are not "
                    "part of the decision rule."
                ),
                "null_threshold": "The selector never uses the direct forecast.",
                "null_calibration_radius": (
                    "Infinite: too few calibration events in the category."
                ),
                "ties": (
                    "Simplest first: never, then ascending thresholds; ascending weights; "
                    "power 1 before 0.5, 2 and 4."
                ),
                "bootstrap": (
                    f"{cfg['bootstrap']} paired event resamples, seed {cfg['seed']}, stratified "
                    "by rotation when pooled. Percentile intervals, conditional on the fits."
                ),
                "pooled_shuffle": (
                    f"All {cfg['shuffles']} repeats of the shuffled-probability ablation, pooled "
                    "over the five ID test blocks. Repeat k permutes the calibrated probability "
                    "inside each block with that block's k-th permutation (seed "
                    f"{cfg['seed']}), keeps the fitted threshold and pools afterwards. The mean "
                    "and range of the MAE and of hard_selector minus shuffled are shown, with no "
                    "interval and no ranking. The first comparison above is repeat 0."
                ),
                "event_id_order": (
                    "Rows sorted by event ID. Spearman rho of the target and of F10 with ID rank, "
                    "and the lag-1 rank correlation of neighbours in that order. Ranks are "
                    "assigned once over all known values, with average ranks for ties, and a "
                    "missing value removes only the pairs it belongs to. permutation_p is a "
                    f"two-sided add-one permutation reference from {cfg['bootstrap']} shuffles "
                    "that keep missing positions fixed. It is descriptive, unadjusted and not "
                    "evidence of independence or of chronology."
                ),
                "implied_risk": (
                    "max_risk_estimate + log10(k) + (1 - k) / ln(10) with k = max_risk_scaling, "
                    "and its margin below -30, both from the last message before the cutoff."
                ),
            },
            "commands": [
                f".venv/r2/Scripts/python.exe ml/src/selector.py --config "
                f"experiments/selector_config.json --stage {stage}"
                for stage in ("fit", "report --output experiments/selector.json")
            ],
            "seeds": {
                "block_fits": cfg["seed"],
                "redraw_splits_and_fits": cfg["redraw_seeds"],
                "bootstrap": cfg["seed"],
                "shuffle": cfg["seed"],
                "id_order_permutations": cfg["seed"],
            },
            "replay_environment": {"OPENBLAS_NUM_THREADS": "1"},
            "fit_environment": runtime,
            "id_blocks": {
                "pooled": pooled,
                "rotations": {n: results[n] for n in rotations},
                "pooled_shuffle": shuffle,
                "event_id_order": diagnostics,
            },
            "flux_blocks": {d: results[f"flux_{d}"] for d in cfg["flux_blocks"]["directions"]},
            "implied_risk_ablation": ablation,
            "original_redraws": redraws,
            "official_transfer": official,
        }
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--stage", choices=("fit", "report"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    cfg, base = read_config(args.config)
    if args.stage == "fit":
        fit_stage(cfg, base)
        return
    args.output.write_text(render(build_report(cfg, base)) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
