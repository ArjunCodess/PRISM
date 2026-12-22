"""Time-ordered proxy validation without calendar timestamps.

The released ESA CDMs carry no calendar date, and event IDs are not shown to be chronological.
The only ordering that is genuinely a clock is ``time_to_tca`` *inside* one event. This module
builds the best forward-in-time evaluations that ordering information allows, and labels each one:

* ``lead_time_*`` (genuine within-event clock). Every training and validation row, features and
  label alike, uses only messages with ``time_to_tca >= 2`` (the cutoff). The model learns "what
  happens between T-``early`` and T-2" and is scored on the real task, "what happens after T-2".
  Nothing observed after the cutoff of any event is used to fit or select anything.
* ``event_id_*`` (NOT chronological). Train on the lowest IDs, validate on the next, test on the
  highest. A diagnostic here tests whether ID order tracks solar-flux covariates, which are
  smooth in calendar time. This is a labelled non-chronological ordering.
* ``f3m_*`` (NOT chronological). The 81-day flux average is a slow drift covariate. Ordering by it
  is a covariate-shift stress test. Which end is "earlier" rests on outside knowledge, so both
  directions are reported.
* ``random_reference`` (no ordering). The same sizes and code path with a random event split.

The policy is the validation-selected guarded decision hurdle of ``fmts_review.fit_systems``,
unchanged. Scores are MAE and the ESA challenge loss (high-risk MSE / F2), with paired
bootstrap intervals over test events.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from build_events import build_event_histories
from constants import CUTOFF_DAYS
from features import build_feature_table
from fmts_remedies import atom_mask, exact_esa, point_report
from fmts_review import clean, fit_systems
from ingest import load_esa_training, realistic_training_events
from scipy.stats import spearmanr
from validate import validate_cdm_frame

ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT / "experiments/fmts_review.json"
OUTPUT = ROOT / "experiments/temporal_proxy.json"
RAW_DIR = ROOT / "data/raw"

CONFIG = {
    "seed": 42,
    "bootstrap_draws": 1000,
    "permutations": 2000,
    "fractions": {"train": 0.6, "validation": 0.2, "test": 0.2},
    "primary_early_days": 4.0,
    "sensitivity_early_days": [3.0, 5.0],
    "random_reference_seeds": [42, 43, 44, 45, 46],
    "covariates": ["F10", "F3M", "SSN", "AP"],
    "ordering_covariate": "F3M",
}
PARTS = ("train", "validation", "test")
# Output name, column of the fit_systems prediction dict.
MODELS = {"persistence": "persistence", "direct": "direct", "policy": "decision_hurdle"}
POINT_KEYS = (
    "mae",
    "floor_mae",
    "nonfloor_mae",
    "esa_loss",
    "esa_undefined",
    "f2",
    "high_mse",
    "recall",
    "precision",
    "tp",
    "fp",
    "fn",
)


# Splits. None of these functions takes an outcome.


def _midpoints(keys):
    """Cumulative mass at the middle of each tie group, so equal keys always stay together."""
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - counts / 2)[inverse] / keys.size


def forward_split(event_ids, key, fractions=None):
    """Train on the smallest keys, validate on the next, test on the largest.

    Equal keys are never separated. Events with a missing key have no position in the ordering
    and are added to training. Fractions apply to the events that have a key.
    """
    fractions = fractions or CONFIG["fractions"]
    ids, key = np.asarray(event_ids), np.asarray(key, dtype=float)
    if ids.size != key.size or np.unique(ids).size != ids.size:
        raise ValueError("one unique event ID per key is required")
    known = np.isfinite(key)
    if not known.any():
        raise ValueError("no event has an ordering key")
    cuts = np.cumsum([fractions["train"], fractions["validation"]])
    group = np.full(ids.size, 0)
    group[known] = np.searchsorted(cuts, _midpoints(key[known]), side="right")
    parts = {name: np.sort(ids[group == i]) for i, name in enumerate(PARTS)}
    check_forward_order(ids, key, parts)
    return parts


def random_split(event_ids, seed, fractions=None):
    fractions = fractions or CONFIG["fractions"]
    ids = np.sort(np.asarray(event_ids))
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_train = int(round(ids.size * fractions["train"]))
    n_validation = int(round(ids.size * fractions["validation"]))
    bounds = (0, n_train, n_train + n_validation, ids.size)
    parts = {
        name: np.sort(shuffled[bounds[i] : bounds[i + 1]]) for i, name in enumerate(PARTS)
    }
    check_partition(ids, parts)
    return parts


def check_partition(event_ids, parts):
    joined = np.concatenate([parts[name] for name in PARTS])
    if np.unique(joined).size != joined.size:
        raise ValueError("event leakage between parts")
    if set(joined.tolist()) != set(np.asarray(event_ids).tolist()):
        raise ValueError("parts must cover every event")
    if any(parts[name].size == 0 for name in PARTS):
        raise ValueError("empty part")


def check_forward_order(event_ids, key, parts):
    """Every training key is below every validation key, which is below every test key.

    Returns the key range of each part. Events without a key sit in training and are skipped.
    """
    check_partition(event_ids, parts)
    lookup = dict(zip(np.asarray(event_ids).tolist(), np.asarray(key, dtype=float), strict=True))
    ranges = {}
    for name in PARTS:
        values = np.array([lookup[i] for i in parts[name].tolist()])
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError(f"{name} has no ordered events")
        ranges[name] = [float(values.min()), float(values.max())]
    if not (ranges["train"][1] < ranges["validation"][0]):
        raise ValueError("training is not strictly earlier than validation")
    if not (ranges["validation"][1] < ranges["test"][0]):
        raise ValueError("validation is not strictly earlier than test")
    return ranges


# Pre-cutoff-only task. The label of a training row is a message the test origin has already seen.


def pre_cutoff_visible(raw, cutoff_days=CUTOFF_DAYS):
    """Only the messages an operator holds at the cutoff, for every event."""
    visible = raw[raw["time_to_tca"] >= cutoff_days]
    if visible.empty or visible["time_to_tca"].min() < cutoff_days:
        raise ValueError("a message after the cutoff reached the pre-cutoff table")
    return visible


def feature_rows(events):
    """Feature table plus, per event, days between the snapshot and the scored message."""
    table = build_feature_table(events)
    horizon = np.array(
        [float(e["snapshot"]["time_to_tca"]) - float(e["target_time_to_tca"]) for e in events]
    )
    return table, horizon


def real_task(raw):
    """Snapshot: last message at or before T-2. Label: the final message."""
    return feature_rows(build_event_histories(raw))


def shifted_task(raw, early_days, cutoff_days=CUTOFF_DAYS):
    """Snapshot: last message at or before T-``early``. Label: last message at or before T-2.

    Built from ``pre_cutoff_visible`` alone, so no field after the cutoff can enter a feature
    or a label.
    """
    if early_days <= cutoff_days:
        raise ValueError("the earlier origin must precede the cutoff")
    visible = pre_cutoff_visible(raw, cutoff_days)
    return feature_rows(build_event_histories(visible, True, early_days))


# Diagnostic: do event IDs track calendar-smooth covariates?


def adjacency_statistic(values):
    return float(np.mean(np.abs(np.diff(values))))


def covariate_smoothness(raw, columns):
    """Spread inside one event (about a week) against spread between events.

    A covariate that is close to constant inside an event but varies across events behaves as a
    slow function of calendar time, which is what the chronology diagnostic assumes.
    """
    grouped = raw.groupby("event_id")[list(columns)]
    within = grouped.std().mean()
    between = grouped.mean().std()
    return {
        name: {
            "mean_within_event_std": float(within[name]),
            "between_event_std": float(between[name]),
            "within_over_between": float(within[name] / between[name]),
        }
        for name in columns
    }


def chronology_diagnostic(event_ids, covariates, permutations, seed):
    """Compare mean |difference| between ID-adjacent events with random orderings.

    A flux average over 81 days barely moves between events a few days apart. If ID order were
    calendar order, adjacent events would differ far less than randomly paired ones. A small
    ratio and a small one-sided p-value would favour a chronological reading. A ratio near one
    shows no sign of it. Neither result recovers a date.
    """
    order = np.argsort(np.asarray(event_ids), kind="stable")
    result = {}
    for name, column in covariates.items():
        values = np.asarray(column, dtype=float)[order]
        ids = np.asarray(event_ids)[order]
        known = np.isfinite(values)
        values, ids = values[known], ids[known]
        observed = adjacency_statistic(values)
        rng = np.random.default_rng(seed)
        null = np.array([adjacency_statistic(rng.permutation(values)) for _ in range(permutations)])
        rho = spearmanr(ids, values)
        result[name] = {
            "events": int(values.size),
            "distinct_values": int(np.unique(values).size),
            "adjacent_mean_abs_difference": observed,
            "permutation_mean": float(null.mean()),
            "permutation_range": [float(null.min()), float(null.max())],
            "ratio_to_permutation_mean": observed / float(null.mean()),
            "one_sided_p_smoother_than_random": float(
                (1 + np.sum(null <= observed)) / (1 + null.size)
            ),
            "spearman_with_event_id": float(rho.statistic),
            "spearman_p": float(rho.pvalue),
        }
    return result


# Scoring.


def _loss(y, forecast):
    value = exact_esa(y, forecast)["esa_loss"]
    return np.nan if value is None else float(value)


def _interval(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return {"ci95": None, "valid_draws": 0, "undefined_draws": int(values.size)}
    return {
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist(),
        "valid_draws": int(valid.size),
        "undefined_draws": int(values.size - valid.size),
    }


def bootstrap(y, forecasts, draws, seed):
    """Paired event resamples. Every forecast is scored on the same resampled events."""
    y = np.asarray(y, dtype=float)
    index = np.random.default_rng(seed).integers(0, y.size, size=(draws, y.size))
    mae, loss = {}, {}
    for name, forecast in forecasts.items():
        forecast = np.asarray(forecast, dtype=float)
        mae[name] = np.abs(y - forecast)[index].mean(axis=1)
        loss[name] = np.array([_loss(y[ix], forecast[ix]) for ix in index])
    report = {"draws": draws, "seed": seed, "models": {}, "difference_from_persistence": {}}
    for name in forecasts:
        report["models"][name] = {"mae": _interval(mae[name]), "esa_loss": _interval(loss[name])}
        if name != "persistence":
            report["difference_from_persistence"][name] = {
                "mae": _interval(mae[name] - mae["persistence"]),
                "esa_loss": _interval(loss[name] - loss["persistence"]),
            }
    return report


def score(y, predictions, cfg, draws, seed):
    """Point scores, then paired intervals, for persistence, direct and the policy."""
    y = np.asarray(y, dtype=float)
    forecasts = {name: np.asarray(predictions[column]) for name, column in MODELS.items()}
    interval = bootstrap(y, forecasts, draws, seed)
    points = {name: point_report(y, forecast, cfg) for name, forecast in forecasts.items()}
    models = {}
    for name, point in points.items():
        models[name] = {
            **{key: point[key] for key in POINT_KEYS},
            "mae_ci95": interval["models"][name]["mae"]["ci95"],
            "esa_loss_ci95": interval["models"][name]["esa_loss"]["ci95"],
            "esa_loss_valid_draws": interval["models"][name]["esa_loss"]["valid_draws"],
        }
    differences = {}
    for name, bands in interval["difference_from_persistence"].items():
        loss = [points[name]["esa_loss"], points["persistence"]["esa_loss"]]
        differences[name] = {
            "mae": {
                "difference": points[name]["mae"] - points["persistence"]["mae"],
                **bands["mae"],
            },
            "esa_loss": {
                "difference": None if None in loss else loss[0] - loss[1],
                **bands["esa_loss"],
            },
        }
    return {
        "events": int(y.size),
        "atom_mass": float(atom_mask(y).mean()),
        "high_risk_events": int((y >= cfg["high_threshold"]).sum()),
        "bootstrap": {"draws": draws, "seed": seed, "pairing": "same resampled events for all"},
        "models": models,
        "policy_minus_persistence": differences["policy"],
        "direct_minus_persistence": differences["direct"],
    }


def describe(frame):
    y = frame["y"].to_numpy(dtype=float)
    flux = frame["F3M"].to_numpy(dtype=float) if "F3M" in frame else np.array([np.nan])
    return {
        "events": int(y.size),
        "atom_mass": float(atom_mask(y).mean()),
        "high_risk_events": int((y >= -6.0).sum()),
        "mean_f3m": float(np.nanmean(flux)) if np.isfinite(flux).any() else None,
        "mean_event_id": float(frame["event_id"].mean()),
    }


def point_scores(y, predictions, cfg):
    y = np.asarray(y, dtype=float)
    return {
        name: {key: point_report(y, predictions[column], cfg)[key] for key in POINT_KEYS}
        for name, column in MODELS.items()
    }


def fit_and_score(parts, cfg, label, extra=None):
    """``parts`` hold train, validation and test frames. Only train and validation are fitted.

    An optional ``same_task_test`` part is scored too. It is never fitted or selected on.
    """
    predictions, _raw, _probability, selection = fit_systems(parts, cfg)
    scored = {
        name: score(
            parts[name]["y"].to_numpy(), predictions[name], cfg,
            CONFIG["bootstrap_draws"], CONFIG["seed"],
        )
        for name in ("test", "same_task_test")
        if name in parts
    }  # fmt: skip
    return {
        "label": label,
        "parts": {name: describe(frame) for name, frame in parts.items()},
        "selected_policy": {
            "threshold": float(selection["decision_parameters"][0]),
            "blend_weight": float(selection["decision_parameters"][1]),
            "persistence_guard": bool(selection["decision_parameters"][2]),
            "old_hurdle_threshold": float(selection["old_mae_threshold"]),
        },
        "validation_point_scores": point_scores(
            parts["validation"]["y"].to_numpy(), predictions["validation"], cfg
        ),
        "test": scored["test"],
        **({"same_task_test": scored["same_task_test"]} if "same_task_test" in scored else {}),
        **(extra or {}),
    }


def take(table, ids):
    return table[table["event_id"].isin(set(np.asarray(ids).tolist()))].copy()


def run_ordering(table, ids_by_part, cfg, label, extra):
    parts = {name: take(table, ids) for name, ids in ids_by_part.items()}
    return fit_and_score(parts, cfg, label, extra)


def lead_time_run(raw, table, id_parts, cfg, early):
    """Fit and select on the pre-cutoff task, then score the real task on held-out events.

    ``id_parts`` assigns events to train, validation and test. Only the test events' real-task
    rows (which hold the final message) are scored. The same test events' pre-cutoff rows give
    the same-task control. No test event contributes a row to fitting or selection.
    """
    shifted, shifted_horizon = shifted_task(raw, early)
    usable = {name: np.intersect1d(id_parts[name], shifted["event_id"]) for name in PARTS}
    parts = {
        "train": take(shifted, usable["train"]),
        "validation": take(shifted, usable["validation"]),
        "test": take(table, id_parts["test"]),
        "same_task_test": take(shifted, usable["test"]),
    }
    if set(parts["train"]["event_id"]) & set(parts["test"]["event_id"]) or set(
        parts["validation"]["event_id"]
    ) & set(parts["test"]["event_id"]):
        raise ValueError("a test event reached fitting or selection")
    extra = {
        "ordering": "time_to_tca inside each event",
        "chronological": "genuine inside each event only; cross-event order unknown",
        "primary": early == CONFIG["primary_early_days"],
        "early_days": early,
        "cutoff_days": CUTOFF_DAYS,
        "shifted_task_events": int(len(shifted)),
        "events_dropped_from_train": int(id_parts["train"].size - usable["train"].size),
        "events_dropped_from_validation": int(
            id_parts["validation"].size - usable["validation"].size
        ),
        "shifted_horizon_days_median": float(np.median(shifted_horizon)),
        "shifted_horizon_days_range": [
            float(shifted_horizon.min()),
            float(shifted_horizon.max()),
        ],
        "latest_message_used_days_to_tca": float(pre_cutoff_visible(raw)["time_to_tca"].min()),
    }
    return fit_and_score(parts, cfg, f"fit on T-{early:g} to T-2, scored on T-2 to final", extra)


# Orchestration.


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_report(raw_dir=RAW_DIR, base_config=BASE_CONFIG, log=print):
    cfg = json.loads(Path(base_config).read_text(encoding="utf-8"))
    cfg = {**cfg, "seed": CONFIG["seed"]}
    raw = validate_cdm_frame(realistic_training_events(load_esa_training(Path(raw_dir))))
    table, real_horizon = real_task(raw)
    ids = table["event_id"].to_numpy()
    log(f"cohort: {len(table)} events, {len(raw)} messages", flush=True)

    flux = {name: table[name].to_numpy(dtype=float) for name in CONFIG["covariates"]}
    report = {
        "analysis": "time-ordered proxy validation; exploratory, labels already examined",
        "chronological_data": False,
        "config": CONFIG,
        "cohort": {
            "events": int(len(table)),
            "messages": int(len(raw)),
            "real_task_horizon_days_median": float(np.median(real_horizon)),
            "real_task_horizon_days_range": [float(real_horizon.min()), float(real_horizon.max())],
        },
        "chronology_diagnostic": chronology_diagnostic(
            ids, flux, CONFIG["permutations"], CONFIG["seed"]
        ),
        "covariate_smoothness": covariate_smoothness(raw, CONFIG["covariates"]),
        "runs": {},
    }

    def record(name, run):
        report["runs"][name] = run
        test = run["test"]
        log(
            name,
            "policy-persistence MAE",
            round(test["policy_minus_persistence"]["mae"]["difference"], 4),
            flush=True,
        )

    # No ordering: same sizes, random event split.
    random_parts = random_split(ids, CONFIG["seed"])
    for seed in CONFIG["random_reference_seeds"]:
        name = "random_reference" if seed == CONFIG["seed"] else f"random_reference_seed{seed}"
        record(
            name,
            run_ordering(
                table, random_split(ids, seed), {**cfg, "seed": seed},
                f"random event split, standard task, split and fit seed {seed}",
                {"ordering": "none", "chronological": "no ordering", "split_seed": seed},
            ),
        )  # fmt: skip

    # Event ID and flux orderings: one forward cut, then the reversed direction as a control.
    keys = {
        "event_id_forward": (ids.astype(float), "event ID ascending"),
        "event_id_reverse": (-ids.astype(float), "event ID descending"),
        "f3m_high_to_low": (-flux["F3M"], "F3M descending (earlier = higher flux)"),
        "f3m_low_to_high": (flux["F3M"], "F3M ascending (earlier = lower flux)"),
    }
    for name, (key, text) in keys.items():
        parts = forward_split(ids, key)
        ranges = check_forward_order(ids, key, parts)
        record(
            name,
            run_ordering(
                table, parts, cfg, text,
                {
                    "ordering": text,
                    "chronological": "NOT chronological",
                    "key_ranges": ranges,
                    "events_without_key": int((~np.isfinite(key)).sum()),
                },
            ),
        )  # fmt: skip

    # Within-event clock: train and validate on messages the cutoff has already seen.
    for early in [CONFIG["primary_early_days"], *CONFIG["sensitivity_early_days"]]:
        record(f"lead_time_{early:g}d", lead_time_run(raw, table, random_parts, cfg, early))
    report["summary"] = summarize(report["runs"])
    report["inputs_sha256"] = {"train_data.zip": sha256(Path(raw_dir) / "train_data.zip")}
    report["source_sha256_lf"] = {
        "ml/src/temporal_proxy.py": sha256_lf(Path(__file__)),
        "ml/src/fmts_review.py": sha256_lf(ROOT / "ml/src/fmts_review.py"),
        "experiments/fmts_review.json": sha256_lf(base_config),
    }
    report["environment"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")
        },
    }
    report["command"] = "python scripts/temporal_proxy.py"
    report["limits"] = LIMITS
    return report


def summarize(runs):
    """Policy minus persistence on each run, copied from the runs (negative favours the policy)."""

    def row(test):
        mae, loss = (test["policy_minus_persistence"][k] for k in ("mae", "esa_loss"))
        return {
            "mae_difference": mae["difference"],
            "mae_ci95": mae["ci95"],
            "esa_loss_difference": loss["difference"],
            "esa_loss_ci95": loss["ci95"],
            "policy_mae": test["models"]["policy"]["mae"],
            "persistence_mae": test["models"]["persistence"]["mae"],
            "policy_esa_loss": test["models"]["policy"]["esa_loss"],
            "persistence_esa_loss": test["models"]["persistence"]["esa_loss"],
            "test_events": test["events"],
            "high_risk_events": test["high_risk_events"],
        }

    summary = {name: row(run["test"]) for name, run in runs.items()}
    for name, run in runs.items():
        if "same_task_test" in run:
            summary[f"{name}_same_task_control"] = row(run["same_task_test"])
    return summary


LIMITS = [
    "No calendar date is released, so no run here is a calendar-time forecast evaluation.",
    "Event-ID and F3M orderings are not chronological. They are covariate-shift probes.",
    "The direction of the F3M ordering rests on outside knowledge of the solar cycle, so both "
    "directions are reported and neither is preferred.",
    "The lead-time runs use a true clock but only inside one event. Events from different dates "
    "are mixed, so cross-event calendar leakage is not controlled.",
    "The lead-time runs change the task (an earlier origin and a pre-cutoff label), so a gap to "
    "the random reference mixes horizon shift with any benefit of strict forward training.",
    "All labels were examined in earlier rounds, so every number here is exploratory.",
    "Intervals resample test events conditional on the fits and ignore fitting and selection "
    "variability. The random-reference seeds show how large that variability is.",
    "Each test set has 10 to 14 high-risk events, so every challenge-loss interval is wide.",
]


def dumps(report):
    return json.dumps(clean(report), indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_report(report, path):
    Path(path).write_bytes(dumps(report).encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--compare", type=Path, help="exit 1 unless the new report equals this file byte for byte"
    )
    args = parser.parse_args(argv)
    output = args.output.resolve()
    for protected in (ROOT / "ml/artifacts", ROOT / "submissions"):
        if output.is_relative_to(protected.resolve()):
            parser.error(f"output cannot be inside {protected}")
    report = build_report(args.raw_dir)
    write_report(report, output)
    print("wrote", output, sha256(output), flush=True)
    if args.compare is not None:
        same = Path(args.compare).read_bytes() == output.read_bytes()
        print("byte-identical to", args.compare, ":", same, flush=True)
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
