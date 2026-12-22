"""Exploratory XGBoost RNG and thread-count sensitivity of the frozen seed-42 ESA fit.

The frozen seed-42 split, labels, preprocessing and ``fmts_review.fit_systems`` are used
unchanged. Only the ``random_state`` and ``n_jobs`` passed to the four XGBoost models are
overridden. Selection stays on the validation split; official values are only reported.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fmts_review  # noqa: E402
from fmts_remedies import point_report  # noqa: E402
from refit_compare import cpu_model, source_hashes, verify_hash  # noqa: E402

ARTIFACTS = ROOT / "ml/artifacts"
REFERENCE = ARTIFACTS / "fmts_review"
CONFIG = ROOT / "experiments/fmts_review.json"
DEFAULT_REPORT = ROOT / "experiments/fit_sensitivity.json"
BASELINE = {"xgboost_seed": 42, "n_jobs": 4}
SEED_GROUPS = {
    "seeds_42_51": list(range(42, 52)),
    "seeds_1042_1051": list(range(1042, 1052)),
}
REVIEWER_PROBED_SEEDS = [1042, 1043, 1044]
THREAD_COUNTS = [1, 2]
SPLITS = ("validation", "test", "official")
REPORTED_MODELS = ("persistence", "decision_hurdle")
VERIFIED_ARRAYS = (
    "raw_floor_probability",
    "calibrated_floor_probability",
    "persistence",
    "direct",
    "residual",
    "mixture_mean",
    "old_hurdle",
    "decision_hurdle",
)
METRICS = ("esa_loss", "f2", "high_mse", "tp", "fp", "fn", "mae", "nonfloor_mae")


def variants():
    """Every (group, xgboost_seed, n_jobs) run; the baseline appears once."""
    runs = [
        {"group": group, "xgboost_seed": seed, "n_jobs": BASELINE["n_jobs"]}
        for group, seeds in SEED_GROUPS.items()
        for seed in seeds
    ]
    runs += [
        {"group": "threads_seed42", "xgboost_seed": BASELINE["xgboost_seed"], "n_jobs": n}
        for n in THREAD_COUNTS
    ]
    return runs


@contextmanager
def xgboost_override(module, seed, n_jobs):
    """Force XGBoost random_state and n_jobs inside ``module`` and count the models built."""
    originals = module.XGBRegressor, module.XGBClassifier
    built = Counter()

    def wrap(cls):
        def build(**params):
            built[cls.__name__] += 1
            return cls(**{**params, "random_state": seed, "n_jobs": n_jobs})

        return build

    module.XGBRegressor, module.XGBClassifier = map(wrap, originals)
    try:
        yield built
    finally:
        module.XGBRegressor, module.XGBClassifier = originals


def load_esa_parts(cfg):
    """Rebuild the frozen seed-42 ESA parts exactly as ``fmts_review.main`` does."""
    m = fmts_review
    raw = m.validate_cdm_frame(m.realistic_training_events(m.load_esa_training(ROOT / "data/raw")))
    frame = m.build_feature_table(m.build_event_histories(raw))
    official = m.attach_official_test_labels(
        m.build_feature_table(
            m.build_event_histories(
                m.validate_cdm_frame(m.load_official_test(ROOT / "data/raw")),
                require_later_target=False,
            )
        ),
        m.load_official_test_labels(ROOT / "data/raw"),
    )
    manifest = m.grouped_splits(frame, cfg["seed"])
    ids = {
        "train": manifest.train_ids,
        "validation": manifest.validation_ids,
        "calibration": manifest.calibration_ids,
        "test": manifest.test_ids,
    }
    frozen = json.loads((ARTIFACTS / "split_manifest.json").read_text())
    if not all(set(ids[k]) == set(frozen[k]) for k in ids):
        raise ValueError("frozen split mismatch")
    m.validate_split(frame, ids)
    parts = {name: frame[frame.event_id.isin(values)].copy() for name, values in ids.items()}
    parts["official"] = official
    return parts


def verify_baseline(parts, predictions, raw, probability, reference=REFERENCE):
    """Compare the baseline fit with the tracked seed-42 test and official archives."""
    result = {}
    for split in ("test", "official"):
        path = reference / f"esa_seed42_{split}_predictions.npz"
        produced = {
            "event_id": parts[split].event_id.to_numpy(),
            "y": parts[split].y.to_numpy(),
            "raw_floor_probability": raw[split],
            "calibrated_floor_probability": probability[split],
            **predictions[split],
        }
        with np.load(path, allow_pickle=False) as tracked:
            arrays = {
                name: bool(
                    name in tracked.files
                    and tracked[name].dtype == np.asarray(produced[name]).dtype
                    and np.array_equal(tracked[name], produced[name], equal_nan=True)
                )
                for name in ("event_id", "y", *VERIFIED_ARRAYS)
            }
        result[split] = {"archive": path.relative_to(ROOT).as_posix(), "arrays_equal": arrays}
    result["all_equal"] = all(all(v["arrays_equal"].values()) for v in result.values())
    return result


def summarize_run(parts, predictions, selection, cfg):
    splits = {}
    for split in SPLITS:
        y = parts[split].y.to_numpy()
        rows = {}
        for model in REPORTED_MODELS:
            report = point_report(y, predictions[split][model], cfg)
            rows[model] = {key: report[key] for key in METRICS}
            rows[model]["high_calls"] = report["tp"] + report["fp"]
        selected, baseline = rows["decision_hurdle"], rows["persistence"]
        rows["decision_hurdle_minus_persistence"] = {
            key: None
            if selected[key] is None or baseline[key] is None
            else selected[key] - baseline[key]
            for key in ("esa_loss", "mae", "nonfloor_mae", "high_calls")
        }
        splits[split] = rows
    return {
        "selected_policy": {
            "hurdle_threshold": selection["decision_parameters"][0],
            "blend_weight": selection["decision_parameters"][1],
            "high_risk_guard": selection["decision_parameters"][2],
        },
        "old_mae_threshold": selection["old_mae_threshold"],
        "splits": splits,
    }


def high_call_flips(candidate, baseline, threshold):
    """Official events whose decision-hurdle high call differs from the baseline run."""
    return int(np.sum((np.asarray(candidate) >= threshold) != (np.asarray(baseline) >= threshold)))


def summarize_group(runs):
    policies = Counter(json.dumps(run["selected_policy"], sort_keys=True) for run in runs)
    summary = {
        "runs": len(runs),
        "selected_policies": [
            {"policy": json.loads(policy), "runs": count} for policy, count in policies.items()
        ],
    }
    for split in ("test", "official"):
        losses = [run["splits"][split]["decision_hurdle"]["esa_loss"] for run in runs]
        persistence = runs[0]["splits"][split]["persistence"]["esa_loss"]
        finite = [loss for loss in losses if loss is not None]
        summary[split] = {
            "persistence_esa_loss": persistence,
            "decision_hurdle_esa_loss_min": min(finite) if finite else None,
            "decision_hurdle_esa_loss_max": max(finite) if finite else None,
            "runs_with_infinite_esa_loss": len(losses) - len(finite),
            "runs_equal_to_persistence_loss": sum(loss == persistence for loss in losses),
            "runs_above_persistence_loss": sum(
                loss is None or loss > persistence for loss in losses
            ),
            "runs_below_persistence_loss": sum(
                loss is not None and loss < persistence for loss in losses
            ),
        }
    return summary


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(fmts_review.clean(report), indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(payload, encoding="utf-8", newline="\n")
        temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    report_path = args.report.resolve()
    if any(
        report_path.is_relative_to(protected)
        for protected in (ARTIFACTS.resolve(), (ROOT / "submissions").resolve())
    ):
        parser.error(f"report cannot be inside a protected directory: {report_path}")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        parser.error("set OPENBLAS_NUM_THREADS=1 before starting Python")

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    provenance = json.loads((REFERENCE / "input_provenance.json").read_text(encoding="utf-8"))
    hashes, hashes_lf = source_hashes(
        {
            "config_sha256": CONFIG,
            "fmts_review_sha256": ROOT / "ml/src/fmts_review.py",
            "fmts_remedies_sha256": ROOT / "ml/src/fmts_remedies.py",
            "script_sha256": Path(__file__).resolve(),
        }
    )
    report = {
        "analysis": "exploratory secondary sensitivity analysis (not a primary result)",
        "command": [sys.executable, *sys.argv],
        "environment": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "packages": {
                name: version(name)
                for name in ("xgboost", "numpy", "pandas", "scipy", "scikit-learn")
            },
        },
        "source_hashes": hashes,
        "source_hashes_lf": hashes_lf,
        "input_sha256": {
            name: verify_hash(ROOT / "data/raw" / name, digest)
            for name, digest in provenance.items()
        },
        "design": {
            "split": "frozen ESA seed-42 split (ml/artifacts/split_manifest.json)",
            "fixed": [
                "split and labels",
                "preprocessing and features",
                "fmts_review.fit_systems code, hyperparameters and candidate grid",
                "sigmoid calibration random_state (cfg seed 42)",
                "policy selection on the validation split only",
            ],
            "varied": "random_state and n_jobs of the three XGBRegressor and one XGBClassifier",
            "baseline": BASELINE,
            "seed_groups": SEED_GROUPS,
            "reviewer_probed_seeds": REVIEWER_PROBED_SEEDS,
            "thread_counts_at_seed42": [*THREAD_COUNTS, BASELINE["n_jobs"]],
            "high_threshold": cfg["high_threshold"],
            "official_use": "reported only; never used for selection",
        },
    }

    parts = load_esa_parts(cfg)
    report["split_counts"] = {name: len(frame) for name, frame in parts.items()}
    fitted = {}
    for variant in variants():
        key = (variant["xgboost_seed"], variant["n_jobs"])
        if key not in fitted:
            with xgboost_override(fmts_review, *key) as built:
                fitted[key] = fmts_review.fit_systems(parts, cfg)
            fitted[key] = (*fitted[key], dict(built))
            print(f"fit seed={key[0]} n_jobs={key[1]}", flush=True)

    baseline_key = (BASELINE["xgboost_seed"], BASELINE["n_jobs"])
    base_predictions, base_raw, base_probability, _, _ = fitted[baseline_key]
    report["baseline_verification"] = verify_baseline(
        parts, base_predictions, base_raw, base_probability
    )
    runs = []
    for variant in variants():
        key = (variant["xgboost_seed"], variant["n_jobs"])
        predictions, _, _, selection, built = fitted[key]
        run = {
            **variant,
            "reviewer_probed": variant["xgboost_seed"] in REVIEWER_PROBED_SEEDS,
            "is_baseline": key == baseline_key,
            "xgboost_models_overridden": built,
            **summarize_run(parts, predictions, selection, cfg),
            "official_decision_hurdle_high_call_flips_vs_baseline": high_call_flips(
                predictions["official"]["decision_hurdle"],
                base_predictions["official"]["decision_hurdle"],
                cfg["high_threshold"],
            ),
        }
        runs.append(run)
    report["runs"] = runs
    groups = {}
    for run in runs:
        groups.setdefault(run["group"], []).append(run)
    groups["threads_seed42"] = [
        run for run in runs if run["xgboost_seed"] == 42 and run["group"] != "seeds_1042_1051"
    ]
    report["summary"] = {name: summarize_group(members) for name, members in groups.items()}
    write_report(report_path, report)
    print(f"Report: {report_path}")
    verified = report["baseline_verification"]["all_equal"]
    print(f"Baseline matches tracked seed-42 arrays: {verified}")
    return 0 if verified else 1


if __name__ == "__main__":
    sys.exit(main())
