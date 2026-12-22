"""Cross-platform determinism probe for the frozen FMTS fit.

Three subcommands, all read-only with respect to ``ml/artifacts`` and ``submissions``:

``analyze``
    Offline. Grades every per-array difference recorded by a ``refit_compare.py``
    report (float noise / small / large) and measures, from the shipped reports, how
    close each changed policy selection was to a tie. With ``--candidate-dir`` (a kept
    ``refit_compare.py --output-dir``) it also gives element-level statistics.

``probe``
    Refits one frozen run (ESA seed 42, which needs ``data/raw``, or the synthetic
    ``sim_clipping_mass0.2_drift0_seed42``, which needs no data) once per controlled
    variant, each in a fresh interpreter, and compares every variant with the shipped
    archive. Variants change only XGBoost threads, tree method, row/column subsampling,
    input dtype, a one-ULP float32 input perturbation, or BLAS/OpenMP environment
    variables. Arrays are kept under ``--output-dir`` for ``compare``.

``compare``
    Compares two ``probe`` output directories (for example Windows and Linux) variant by
    variant, so the effect of a setting can be checked across platforms.

Nothing here changes the frozen protocol; variants are diagnostics, never release fits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
sys.path.insert(0, str(ROOT / "scripts"))

import platform_tolerance as pt  # noqa: E402

ARTIFACTS = ROOT / "ml/artifacts"
REFERENCE = ARTIFACTS / "fmts_review"
CONFIG = ROOT / "experiments/fmts_review.json"
SIM_RUN = ("clipping", 0.2, False, 42)
SIM_LABEL = "sim_clipping_mass0.2_drift0_seed42"
PROBE_ARRAYS = (
    "raw_floor_probability",
    "calibrated_floor_probability",
    "persistence",
    "direct",
    "residual",
    "mixture_mean",
    "old_hurdle",
    "decision_hurdle",
    "known_clipping_tobit",
)
# name -> XGBoost parameter overrides, environment overrides, input transform.
VARIANTS = {
    "baseline": ({}, {}, None),
    "baseline_repeat": ({}, {}, None),
    "n_jobs_1": ({"n_jobs": 1}, {}, None),
    "n_jobs_2": ({"n_jobs": 2}, {}, None),
    "n_jobs_8": ({"n_jobs": 8}, {}, None),
    "tree_method_exact": ({"tree_method": "exact"}, {}, None),
    "tree_method_approx": ({"tree_method": "approx"}, {}, None),
    "no_row_subsample": ({"subsample": 1.0}, {}, None),
    "no_row_subsample_n_jobs_1": ({"subsample": 1.0, "n_jobs": 1}, {}, None),
    "no_column_subsample": ({"colsample_bytree": 1.0}, {}, None),
    "no_column_subsample_n_jobs_1": ({"colsample_bytree": 1.0, "n_jobs": 1}, {}, None),
    "no_subsample": ({"subsample": 1.0, "colsample_bytree": 1.0}, {}, None),
    "no_subsample_n_jobs_1": ({"subsample": 1.0, "colsample_bytree": 1.0, "n_jobs": 1}, {}, None),
    "float32_inputs": ({}, {}, "float32"),
    "one_ulp_float32_inputs": ({}, {}, "ulp"),
    "openblas_threads_1": ({}, {"OPENBLAS_NUM_THREADS": "1"}, None),
    "omp_threads_1": ({}, {"OMP_NUM_THREADS": "1"}, None),
}
PROTECTED = (ARTIFACTS, ROOT / "submissions")
XGBOOST_ARRAYS = ("raw_floor_probability", "direct", "residual")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False, default=_default) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def refuse_protected(parser, *paths):
    for path in paths:
        if path is not None and any(
            Path(path).resolve().is_relative_to(p.resolve()) for p in PROTECTED
        ):
            parser.error(f"output cannot be inside a protected directory: {path}")


def environment():
    from refit_compare import cpu_model

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "packages": {
            name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")
        },
        "env": {
            key: os.environ.get(key)
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


# ---------------------------------------------------------------- analyze


def _selection_flips(report_entry):
    changes = report_entry.get("selected_policy_changes") or {}
    return sorted(key.strip("/") for key in changes)


def analyze_report(report, reference_dir=REFERENCE, candidate_dir=None, min_margin=None):
    """Grade a refit_compare report and measure near-ties in the shipped selections."""
    min_margin = pt.DEFAULT_MIN_SELECTION_MARGIN if min_margin is None else min_margin
    grades = Counter()
    by_array = {}
    for name, entry in report["archives"].items():
        with np.load(reference_dir / name, allow_pickle=False) as arrays:
            dtypes = {key: arrays[key].dtype for key in arrays.files}
        for array in dtypes:
            difference = entry["array_differences"].get(array)
            maximum = 0.0 if difference is None else difference["max_abs_difference"]
            kind = "float" if np.issubdtype(dtypes[array], np.floating) else "discrete"
            grade = (
                ("identical" if difference is None else "discrete_mismatch")
                if kind == "discrete"
                else pt.classify_max_difference(maximum, exact=difference is None)
            )
            grades[(kind, grade)] += 1
            slot = by_array.setdefault(pt.array_family(array), Counter())
            slot[grade] += 1

    selections = []
    for name, entry in report["archives"].items():
        if name == "esa_seed42_official_predictions.npz":
            continue  # shares one fit (and one selection) with esa_seed42_test
        label = name.removesuffix("_predictions.npz").rsplit("_", 1)[0]
        reference = read_json(reference_dir / f"{label}.json")["selection"]
        changes = entry.get("selected_policy_changes") or {}
        policy_change = changes.get("/decision_parameters")
        refit_choice = None if policy_change is None else tuple(policy_change["refit"])
        margins = pt.policy_margins(reference["candidates"], refit_choice)
        candidate_margin = None
        if candidate_dir is not None and refit_choice is not None:
            refit = read_json(Path(candidate_dir) / _dataset_dir(label) / f"{label}.json")
            candidate_margin = pt.policy_margins(
                refit["selection"]["candidates"], tuple(reference["decision_parameters"])
            )["between_choices"]
        selections.append(
            {
                "run": label,
                "changed": _selection_flips(entry),
                "reference_policy": reference["decision_parameters"],
                "refit_policy": None if refit_choice is None else list(refit_choice),
                "reference_runner_up_margin": margins["runner_up"],
                "reference_margin_to_refit_choice": margins["between_choices"],
                "refit_margin_to_reference_choice": candidate_margin,
                "old_mae_threshold": None
                if "/old_mae_threshold" not in changes
                else changes["/old_mae_threshold"],
            }
        )
    summary = pt.summarize_selection_margins(selections, min_margin)
    result = {
        "archives": len(report["archives"]),
        "arrays": sum(grades.values()),
        "array_grades": {f"{k}/{g}": n for (k, g), n in sorted(grades.items())},
        "array_grades_by_family": {k: dict(v) for k, v in sorted(by_array.items())},
        "grade_thresholds": {
            "float_noise_max_abs": pt.FLOAT_NOISE,
            "small_max_abs": pt.SMALL_DIFFERENCE,
        },
        "selection_runs": len(selections),
        "selection_summary": summary,
        "selections": selections,
    }
    if candidate_dir is not None:
        result["element_statistics"] = element_statistics(report, reference_dir, candidate_dir)
    return result


def _dataset_dir(label):
    return "esa" if label.startswith("esa_") else "simulation"


def element_statistics(report, reference_dir, candidate_dir):
    """Per-array-family element statistics from kept refit archives."""
    families = {}
    per_archive = {}
    for name in sorted(report["archives"]):
        label = name.removesuffix("_predictions.npz").rsplit("_", 1)[0]
        candidate = Path(candidate_dir) / _dataset_dir(label) / name
        comparison = pt.compare_archive(reference_dir / name, candidate)
        per_archive[name] = {
            key: {
                field: value[field]
                for field in ("kind", "status", "max_abs", "median_abs", "elements_unequal")
                if field in value
            }
            for key, value in comparison["arrays"].items()
            if value["status"] != "identical"
        }
        for key, value in comparison["arrays"].items():
            group = pt.array_family(key)
            group = key if group == "point_prediction" else group  # one entry per model
            family = families.setdefault(
                group,
                {"arrays": 0, "elements": 0, "elements_unequal": 0, "max_abs": [], "median": []},
            )
            family["arrays"] += 1
            family["elements"] += value["elements"]
            family["elements_unequal"] += value["elements_unequal"]
            if value["kind"] == "float":
                family["max_abs"].append(value["max_abs"])
                family["median"].append(value["median_abs"])
    for family in families.values():
        maxima, medians = family.pop("max_abs"), family.pop("median")
        if maxima:
            family["max_abs_max"] = float(np.max(maxima))
            family["max_abs_median_over_arrays"] = float(np.median(maxima))
            family["median_abs_median_over_arrays"] = float(np.median(medians))
            family["arrays_max_abs_below_float_noise"] = int(
                np.sum(np.asarray(maxima) < pt.FLOAT_NOISE)
            )
    return {"families": dict(sorted(families.items())), "per_archive": per_archive}


# ---------------------------------------------------------------- probe


@contextmanager
def xgboost_variant(module, overrides, transform):
    """Apply XGBoost parameter overrides and an input transform inside ``module``."""
    originals = module.XGBRegressor, module.XGBClassifier
    built = []

    def cast(frame):
        if transform is None:
            return frame
        values = frame.to_numpy(dtype=np.float32, copy=True)
        if transform == "ulp" and len(built) and frame.shape[0] == built[0][1]:
            rng = np.random.default_rng(0)
            finite = np.flatnonzero(np.isfinite(values))
            chosen = rng.choice(finite, size=max(1, finite.size // 1000), replace=False)
            flat = values.reshape(-1)
            flat[chosen] = np.nextafter(flat[chosen], np.float32(np.inf))
        return frame.__class__(values, index=frame.index, columns=frame.columns)

    def wrap(cls):
        def build(**params):
            model = cls(**{**params, **overrides})
            fit, predict = model.fit, model.predict

            def fit_cast(x, y, **kw):
                built.append((model, x.shape[0]))
                return fit(cast(x), y, **kw)

            model.fit = fit_cast
            model.predict = lambda x, **kw: predict(cast(x), **kw)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba
                model.predict_proba = lambda x, **kw: proba(cast(x), **kw)
            return model

        return build

    module.XGBRegressor, module.XGBClassifier = map(wrap, originals)
    try:
        yield built
    finally:
        module.XGBRegressor, module.XGBClassifier = originals


def load_parts(dataset, cfg):
    import fmts_review

    if dataset == "esa":
        import fit_sensitivity

        return fit_sensitivity.load_esa_parts(cfg), "esa_seed42", ("test", "official"), False
    mechanism, rate, drift, seed = SIM_RUN
    frame, manifest = fmts_review.simulation(seed, rate, mechanism, drift, {**cfg, "seed": seed})
    parts = {name: frame[frame.event_id.isin(ids)].copy() for name, ids in manifest.items()}
    return parts, SIM_LABEL, ("test",), True


def feature_digests(parts):
    from train_regressor import numeric_columns

    columns = [
        c
        for c in numeric_columns(parts["train"])
        if c not in ("event_time", "mission_id", "target_time_to_tca")
    ]
    out = {}
    for name, frame in parts.items():
        x = frame.reindex(columns=columns).to_numpy(dtype=np.float64)
        out[name] = {
            "float64_sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
            "float32_sha256": hashlib.sha256(x.astype(np.float32).tobytes()).hexdigest(),
        }
    return columns, out


def old_threshold_curve(parts, built, columns):
    """Validation MAE of the old hurdle at each threshold, from the fitted models."""
    regressors = [m for m, _ in built if not hasattr(m, "predict_proba")]
    classifier = next(m for m, _ in built if hasattr(m, "predict_proba"))
    val = parts["validation"]
    x = val.reindex(columns=columns)
    raw = classifier.predict_proba(x)[:, 1]
    nonfloor = np.clip(val.risk.to_numpy() + regressors[2].predict(x), -30, 0)
    y = val.y.to_numpy()
    return {
        f"{t:.2f}": float(np.mean(np.abs(y - np.where(raw >= t, -30, nonfloor))))
        for t in np.linspace(0.05, 0.95, 19)
    }


def fit_variant(dataset, variant, output_dir):
    """Child process: one fit under one variant; arrays and selection to ``output_dir``."""
    import fmts_review

    cfg = read_json(CONFIG)
    cfg = {**cfg, "seed": 42}
    overrides, _, transform = VARIANTS[variant]
    parts, label, splits, known_clipping = load_parts(dataset, cfg)
    columns, digests = feature_digests(parts)
    with xgboost_variant(fmts_review, overrides, transform) as built:
        predictions, raw, probability, selection = fmts_review.fit_systems(
            parts, cfg, known_clipping
        )
    arrays = {}
    for split in splits:
        arrays[f"{split}/raw_floor_probability"] = raw[split]
        arrays[f"{split}/calibrated_floor_probability"] = probability[split]
        for model, values in predictions[split].items():
            arrays[f"{split}/{model}"] = np.asarray(values)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / f"{dataset}_{variant}.npz", **arrays)
    candidates = [
        {
            "parameters": list(row["parameters"]),
            "validation": {k: row["validation"][k] for k in pt.SELECTION_FIELDS},
        }
        for row in selection["candidates"]
    ]
    write_json(
        output_dir / f"{dataset}_{variant}.json",
        {
            "dataset": dataset,
            "label": label,
            "variant": variant,
            "xgboost_overrides": overrides,
            "input_transform": transform,
            "xgboost_models_built": len(built),
            "environment": environment(),
            "feature_columns": len(columns),
            "feature_digests": digests,
            "decision_parameters": selection["decision_parameters"],
            "old_mae_threshold": float(selection["old_mae_threshold"]),
            "old_threshold_validation_mae": old_threshold_curve(parts, built, columns),
            "candidates": candidates,
            "sigmoid_coefficient": selection["sigmoid_coefficient"],
        },
    )


def reference_arrays(dataset):
    label = "esa_seed42" if dataset == "esa" else SIM_LABEL
    splits = ("test", "official") if dataset == "esa" else ("test",)
    out = {}
    for split in splits:
        with np.load(REFERENCE / f"{label}_{split}_predictions.npz", allow_pickle=False) as z:
            for name in PROBE_ARRAYS:
                if name in z.files:
                    out[f"{split}/{name}"] = z[name]
    return out, read_json(REFERENCE / f"{label}.json")["selection"]


def summarize_variant(arrays, meta, reference, reference_selection, atol, rtol):
    comparison = {
        name: pt.compare_array(reference[name], arrays[name], atol=atol, rtol=rtol)
        for name in sorted(reference)
        if name in arrays
    }
    margin = pt.policy_margins(
        meta["candidates"], tuple(reference_selection["decision_parameters"])
    )
    return {
        "xgboost_overrides": meta["xgboost_overrides"],
        "input_transform": meta["input_transform"],
        "env": {k: v for k, v in meta["environment"]["env"].items() if v is not None},
        "xgboost_models_built": meta["xgboost_models_built"],
        "identical_to_shipped": all(v["status"] == "identical" for v in comparison.values()),
        "arrays": {
            name: {
                k: v[k]
                for k in ("status", "max_abs", "median_abs", "elements_unequal", "elements")
                if k in v
            }
            for name, v in comparison.items()
        },
        "decision_parameters": meta["decision_parameters"],
        "decision_parameters_match_shipped": list(meta["decision_parameters"])
        == list(reference_selection["decision_parameters"]),
        "selection_runner_up_margin": margin["runner_up"],
        "old_mae_threshold": meta["old_mae_threshold"],
        "old_mae_threshold_match_shipped": meta["old_mae_threshold"]
        == reference_selection["old_mae_threshold"],
        "old_threshold_margin": pt.threshold_margin(meta["old_threshold_validation_mae"]),
    }


def run_probe(datasets, variants, output_dir, atol, rtol):
    """Fit every variant in a fresh interpreter, then summarize the output directory."""
    failures = {}
    for dataset in datasets:
        for variant in variants:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **VARIANTS[variant][1]}
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "_fit",
                dataset,
                variant,
                str(output_dir),
            ]
            completed = subprocess.run(command, env=env, capture_output=True, text=True)
            if completed.returncode:
                failures[f"{dataset}_{variant}"] = completed.stderr[-2000:]
                print(f"{dataset} {variant}: FAILED", flush=True)
            else:
                print(f"{dataset} {variant}: done", flush=True)
    result = summarize_directory(output_dir, datasets, atol, rtol)
    result["failed_runs"] = failures
    return result


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_directory(output_dir, datasets=("esa", "simulation"), atol=None, rtol=None):
    """Summarize every fitted variant already in ``output_dir`` against the shipped archive."""
    atol = pt.DEFAULT_ATOL if atol is None else atol
    rtol = pt.DEFAULT_RTOL if rtol is None else rtol
    output_dir = Path(output_dir)
    result = {
        "environment": _first_env(output_dir),
        "atol": atol,
        "rtol": rtol,
        "datasets": {},
        "identical_groups": {},
        "not_run": {},
    }
    for dataset in datasets:
        reference, reference_selection = reference_arrays(dataset)
        rows, digests = {}, {}
        for variant in VARIANTS:
            path = output_dir / f"{dataset}_{variant}.npz"
            if not path.is_file() or not path.with_suffix(".json").is_file():
                result["not_run"].setdefault(dataset, []).append(variant)
                continue
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            meta = read_json(path.with_suffix(".json"))
            row = summarize_variant(arrays, meta, reference, reference_selection, atol, rtol)
            row["feature_digests"] = meta["feature_digests"]
            row["archive_sha256"] = _sha256(path)
            rows[variant] = row
            digests.setdefault(row["archive_sha256"], []).append(variant)
        result["datasets"][dataset] = rows
        result["identical_groups"][dataset] = sorted(
            (sorted(group) for group in digests.values()), key=lambda g: (-len(g), g)
        )
    return result


def against_refit(probe_dir, refit_dir, atol=None, rtol=None):
    """Compare each probe variant with the same run in a kept refit_compare output."""
    atol = pt.DEFAULT_ATOL if atol is None else atol
    rtol = pt.DEFAULT_RTOL if rtol is None else rtol
    runs = {
        "esa": ("esa", "esa_seed42", ("test", "official")),
        "simulation": ("simulation", SIM_LABEL, ("test",)),
    }
    out = {}
    for dataset, (folder, label, splits) in runs.items():
        archives = {}
        for split in splits:
            with np.load(Path(refit_dir) / folder / f"{label}_{split}_predictions.npz") as z:
                archives[split] = {k: z[k] for k in z.files}
        rows = {}
        for path in sorted(Path(probe_dir).glob(f"{dataset}_*.npz")):
            with np.load(path) as z:
                arrays = {
                    k: pt.compare_array(
                        archives[k.split("/")[0]][k.split("/")[1]], z[k], atol, rtol
                    )
                    for k in z.files
                    if k.split("/")[1] in archives[k.split("/")[0]]
                }
            xgboost = [v for k, v in arrays.items() if k.split("/")[1] in XGBOOST_ARRAYS]
            rows[path.stem.removeprefix(f"{dataset}_")] = {
                "identical": all(v["status"] == "identical" for v in arrays.values()),
                "xgboost_outputs_identical": all(v["status"] == "identical" for v in xgboost),
                "xgboost_max_abs": max(v["max_abs"] for v in xgboost),
            }
        out[dataset] = rows
    return out


def compare_probes(left, right, atol, rtol):
    """Variant-by-variant comparison of two probe output directories."""
    rows = {}
    for path in sorted(Path(left).glob("*.npz")):
        other = Path(right) / path.name
        if not other.is_file():
            continue
        with np.load(path) as a, np.load(other) as b:
            arrays = {
                k: pt.compare_array(a[k], b[k], atol=atol, rtol=rtol)
                for k in sorted(set(a.files) & set(b.files))
            }
        meta_a = read_json(path.with_suffix(".json"))
        meta_b = read_json(other.with_suffix(".json"))
        rows[path.stem] = {
            "identical": all(v["status"] == "identical" for v in arrays.values()),
            "max_abs": max((v.get("max_abs") or 0.0) for v in arrays.values()),
            "features_identical": meta_a["feature_digests"] == meta_b["feature_digests"],
            "decision_parameters": [meta_a["decision_parameters"], meta_b["decision_parameters"]],
            "old_mae_threshold": [meta_a["old_mae_threshold"], meta_b["old_mae_threshold"]],
            "arrays": {
                k: {
                    f: v[f]
                    for f in ("status", "max_abs", "median_abs", "elements_unequal")
                    if f in v
                }
                for k, v in arrays.items()
            },
        }
    return {
        "left": {"directory": str(left), "environment": _first_env(left)},
        "right": {"directory": str(right), "environment": _first_env(right)},
        "variants": rows,
    }


def _first_env(directory):
    for path in sorted(Path(directory).glob("*.json")):
        return read_json(path)["environment"]
    return None


def _report_digest(path):
    report = read_json(path)
    return report, {
        "platform": report.get("platform"),
        "cpu": report.get("cpu"),
        "logical_cpus": report.get("logical_cpus"),
        "python": report.get("python"),
        "sha256": _sha256(path),
    }


def refit_agreement(first, second):
    """How far two refit_compare reports (same reference) agree on every recorded difference."""
    equal = unequal = 0
    for name, entry in first["archives"].items():
        a, b = entry["array_differences"], second["archives"][name]["array_differences"]
        for key in a.keys() | b.keys():
            same = a.get(key, {}).get("max_abs_difference") == b.get(key, {}).get(
                "max_abs_difference"
            )
            equal += same
            unequal += not same
    archives = first["archives"]
    return {
        "differing_arrays_with_equal_max_abs_difference": equal,
        "differing_arrays_with_unequal_max_abs_difference": unequal,
        "archives_with_equal_policy_changes": sum(
            archives[n]["selected_policy_changes"]
            == second["archives"][n]["selected_policy_changes"]
            for n in archives
        ),
        "archives_with_equal_metric_changes": sum(
            archives[n]["metric_changes"] == second["archives"][n]["metric_changes"]
            for n in archives
        ),
        "archives": len(archives),
    }


def assemble(args):
    ci, ci_meta = _report_digest(args.ci_refit_report)
    wsl, wsl_meta = _report_digest(args.wsl_refit_report)
    wsl_analysis = analyze_report(wsl, candidate_dir=args.wsl_refit_dir)
    wsl_analysis["element_statistics"].pop("per_archive")
    cross = compare_probes(args.windows_dir, args.linux_dir, args.atol, args.rtol)
    for row in cross["variants"].values():
        row.pop("arrays")
    return {
        "linux_ci_refit": {"report": ci_meta, **analyze_report(ci)},
        "linux_wsl_refit": {
            "report": wsl_meta,
            **wsl_analysis,
            "agreement_with_ci_refit": refit_agreement(ci, wsl),
        },
        "windows_probe": summarize_directory(args.windows_dir, atol=args.atol, rtol=args.rtol),
        "linux_probe": summarize_directory(args.linux_dir, atol=args.atol, rtol=args.rtol),
        "windows_vs_linux_probe": cross,
        "windows_probe_vs_linux_refit": against_refit(
            args.windows_dir, args.wsl_refit_dir, args.atol, args.rtol
        ),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_fit":
        fit_variant(argv[1], argv[2], Path(argv[3]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="grade an existing refit_compare report")
    a.add_argument("--refit-report", type=Path, required=True)
    a.add_argument("--candidate-dir", type=Path, help="kept refit_compare --output-dir")
    a.add_argument("--report", type=Path, required=True)
    p = sub.add_parser("probe", help="controlled refits of one frozen run")
    p.add_argument("--dataset", choices=("esa", "simulation", "both"), default="both")
    p.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    c = sub.add_parser("compare", help="compare two probe output directories")
    c.add_argument("--left", type=Path, required=True)
    c.add_argument("--right", type=Path, required=True)
    c.add_argument("--report", type=Path, required=True)
    s = sub.add_parser("summarize", help="summarize an existing probe output directory")
    s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--report", type=Path, required=True)
    r = sub.add_parser("assemble", help="build the recorded platform_probe.json offline")
    r.add_argument("--ci-refit-report", type=Path, required=True)
    r.add_argument("--wsl-refit-report", type=Path, required=True)
    r.add_argument("--wsl-refit-dir", type=Path, required=True)
    r.add_argument("--windows-dir", type=Path, required=True)
    r.add_argument("--linux-dir", type=Path, required=True)
    r.add_argument("--report", type=Path, required=True)
    for each in (a, p, c, s, r):
        each.add_argument("--atol", type=float, default=pt.DEFAULT_ATOL)
        each.add_argument("--rtol", type=float, default=pt.DEFAULT_RTOL)
    args = parser.parse_args(argv)
    refuse_protected(parser, args.report, args.output_dir if args.command == "probe" else None)

    command = [Path(sys.executable).name, "scripts/platform_probe.py", *argv]
    if args.command == "analyze":
        report = read_json(args.refit_report)
        payload = {
            "command": command,
            "refit_report": {
                "platform": report.get("platform"),
                "cpu": report.get("cpu"),
                "sha256": hashlib.sha256(args.refit_report.read_bytes()).hexdigest(),
            },
            **analyze_report(report, candidate_dir=args.candidate_dir),
        }
    elif args.command == "probe":
        datasets = ("esa", "simulation") if args.dataset == "both" else (args.dataset,)
        payload = {
            "command": command,
            **run_probe(datasets, args.variants, args.output_dir.resolve(), args.atol, args.rtol),
        }
    elif args.command == "compare":
        payload = {
            "command": command,
            **compare_probes(args.left, args.right, args.atol, args.rtol),
        }
    elif args.command == "summarize":
        payload = {"command": command, **summarize_directory(args.output_dir, atol=args.atol)}
    else:
        payload = {"command": command, **assemble(args)}
    write_json(args.report, payload)
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
