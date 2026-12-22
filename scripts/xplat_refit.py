"""Refit the cross-platform deterministic FMTS variant and write a diffable hash report.

The variant is defined in ``ml/src/xplat_fit.py``. It is an additional, clearly labelled
fit, never a replacement for the frozen protocol, and nothing here writes to
``ml/artifacts`` or ``submissions``.

``run``
    Refits the 6 ESA archives (seeds 42-46 test, seed 42 official; needs the Kelvins
    inputs, from ``data/raw`` or ``--zenodo-zip``) and the 60 simulation archives. Writes
    a JSON report with the SHA-256 of every array, of every archive, and of the canonical
    ESA feature columns, plus headline metrics against the shipped frozen reports. The
    ``hashes`` section holds no environment fields, so it can be diffed across machines.

``compare``
    Compares two ``run`` reports (for example Windows and Linux) hash by hash. With
    ``--left-dir``/``--right-dir`` (kept ``--output-dir`` archives) it also gives the
    largest absolute difference of each differing array.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
sys.path.insert(0, str(ROOT / "scripts"))

ARTIFACTS = ROOT / "ml/artifacts"
REFERENCE = ARTIFACTS / "fmts_review"
CONFIG = ROOT / "experiments/fmts_review.json"
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, allow_nan=False, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def protected(path):
    path = Path(path).resolve()
    return any(path.is_relative_to(p.resolve()) for p in (ARTIFACTS, ROOT / "submissions"))


def esa_inputs(zenodo_zip, work):
    """Feature tables exactly as ``fmts_review.main`` builds them."""
    from build_events import build_event_histories
    from features import build_feature_table
    from ingest import (
        attach_official_test_labels,
        load_esa_training,
        load_official_test,
        load_official_test_labels,
        realistic_training_events,
    )
    from refit_compare import prepare_inputs
    from validate import validate_cdm_frame
    from xplat_fit import with_deterministic_slopes

    expected = read_json(REFERENCE / "input_provenance.json")
    input_root, verified = prepare_inputs(work, expected, zenodo_zip)
    raw_dir = input_root / "data/raw"
    raw = validate_cdm_frame(realistic_training_events(load_esa_training(raw_dir)))
    events = build_event_histories(raw)
    frozen = build_feature_table(events)
    frame = with_deterministic_slopes(frozen, events)
    official_events = build_event_histories(
        validate_cdm_frame(load_official_test(raw_dir)), require_later_target=False
    )
    frozen_official = build_feature_table(official_events)
    labels = load_official_test_labels(raw_dir)
    official = attach_official_test_labels(
        with_deterministic_slopes(frozen_official, official_events), labels
    )
    # Diagnostics only: the variant's tables before the float32 cast, and the frozen
    # tables (np.linalg.lstsq slopes), which are not fit inputs of the variant.
    diagnostics = {
        "esa_features_float64": feature_hashes(frame, "float64"),
        "official_features_float64": feature_hashes(official, "float64"),
        "frozen_esa_features": feature_hashes(frozen),
        "frozen_official_features": feature_hashes(frozen_official),
    }
    return frame, official, verified, diagnostics


def feature_hashes(frame, precision="float32"):
    """Per-column SHA-256 of the features, rows sorted by event.

    ``float32`` is the canonical matrix XGBoost sees (the fit input). ``float64`` is the
    table before that cast, hashed for diagnosis only: it can differ across platforms in
    bits the float32 cast removes.
    """
    from train_regressor import numeric_columns
    from xplat_fit import array_digest, canonical_features

    ordered = frame.sort_values("event_id", kind="stable")
    columns = numeric_columns(ordered)
    if precision == "float32":
        matrix = canonical_features(ordered.reindex(columns=columns))
    else:
        matrix = ordered.reindex(columns=columns).to_numpy(dtype=np.float64, na_value=np.nan)
        matrix = np.where(np.isnan(matrix), np.nan, matrix) + 0.0
    return {
        "rows": len(ordered),
        "event_id_sha256": array_digest(ordered.event_id.to_numpy(dtype=np.int64)),
        f"canonical_{precision}_sha256": array_digest(matrix),
        f"canonical_{precision}_columns": {
            c: array_digest(matrix[:, j]) for j, c in enumerate(columns)
        },
    }


def esa_jobs(frame, official, cfg):
    from split import grouped_splits

    frozen = read_json(ARTIFACTS / "split_manifest.json")
    for seed in cfg["redraw_seeds"]:
        manifest = grouped_splits(frame, seed)
        ids = {
            "train": manifest.train_ids,
            "validation": manifest.validation_ids,
            "calibration": manifest.calibration_ids,
            "test": manifest.test_ids,
        }
        if seed == 42 and not all(set(ids[k]) == set(frozen[k]) for k in ids):
            raise ValueError("frozen split mismatch")
        yield f"esa_seed{seed}", seed, ids, official if seed == 42 else None


def simulation_jobs(cfg):
    for mechanism in cfg["simulation"]["mechanisms"]:
        for rate in cfg["simulation"]["floor_rates"]:
            for drift in cfg["simulation"]["drift"]:
                for seed in cfg["redraw_seeds"]:
                    label = f"sim_{mechanism}_mass{rate}_drift{int(drift)}_seed{seed}"
                    yield label, seed, (seed, rate, mechanism, drift)


def fit_one(label, seed, frame, manifest, transfer, sim_args, cfg, variant, n_jobs, keep_dir):
    import xplat_fit

    if sim_args is not None:
        import fmts_review

        frame, manifest = fmts_review.simulation(*sim_args, cfg)
    started = time.perf_counter()
    archives, report = xplat_fit.run_dataset(
        label, frame, manifest, {**cfg, "seed": seed}, transfer, variant, n_jobs
    )
    report["fit_seconds"] = round(time.perf_counter() - started, 2)
    if keep_dir is not None:
        for name, arrays in archives.items():
            np.savez_compressed(Path(keep_dir) / f"{name}_predictions.npz", **arrays)
    return label, clean(report)


def frozen_summary(label, split):
    path = REFERENCE / f"{label}.json"
    if not path.is_file():
        return None
    report = read_json(path)
    models = report["evaluations"][split]["models"]
    from xplat_fit import HEADLINE, METRICS

    return {
        "decision_parameters": report["selection"]["decision_parameters"],
        "old_mae_threshold": report["selection"]["old_mae_threshold"],
        "metrics": {m: {k: models[m].get(k) for k in METRICS} for m in HEADLINE if m in models},
    }


def headline(runs):
    """Variant against the shipped frozen fit, ESA only."""
    rows = {}
    for label, run in sorted(runs.items()):
        if not label.startswith("esa_"):
            continue
        for archive, entry in run["archives"].items():
            split = archive.rsplit("_", 1)[1]
            frozen = frozen_summary(label, split)
            rows[archive] = {
                "variant": {
                    "decision_parameters": run["selection"]["decision_parameters"],
                    "old_mae_threshold": run["selection"]["old_mae_threshold"],
                    "metrics": entry["metrics"],
                },
                "frozen": frozen,
            }
    return rows


def simulation_summary(runs):
    """Mean test MAE and decision cost-free headline over the 60 simulation runs."""
    out = {}
    for model in ("persistence", "decision_hurdle", "old_hurdle", "mixture_mean"):
        variant, frozen = [], []
        for label, run in runs.items():
            if not label.startswith("sim_"):
                continue
            variant.append(run["archives"][f"{label}_test"]["metrics"][model]["mae"])
            reference = frozen_summary(label, "test")
            if reference is not None:
                frozen.append(reference["metrics"][model]["mae"])
        if variant:
            out[model] = {
                "runs": len(variant),
                "variant_mean_test_mae": float(np.mean(variant)),
                "frozen_mean_test_mae": float(np.mean(frozen)) if frozen else None,
            }
    policy_same = sum(
        run["selection"]["decision_parameters"]
        == (frozen_summary(label, "test") or {}).get("decision_parameters")
        for label, run in runs.items()
        if label.startswith("sim_")
    )
    out["decision_policy_same_as_frozen"] = policy_same
    return out


def run(args):
    import xplat_fit

    cfg = read_json(CONFIG)
    for path in (args.report, args.output_dir):
        if path is not None and protected(path):
            raise SystemExit(f"output cannot be inside a protected directory: {path}")
    keep = None
    if args.output_dir is not None:
        keep = args.output_dir.resolve()
        keep.mkdir(parents=True, exist_ok=False)
    environment = {
        "command": [sys.executable, *sys.argv],
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "packages": {name: version(name) for name in PACKAGES},
        "thread_environment": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    }
    try:
        from refit_compare import cpu_model

        environment["cpu"] = cpu_model()
    except Exception as error:  # noqa: BLE001 - diagnostic only
        environment["cpu"] = f"unknown ({type(error).__name__})"
    sources = {
        name: hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name, path in (
            ("xplat_fit_lf", "ml/src/xplat_fit.py"),
            ("fmts_review_lf", "ml/src/fmts_review.py"),
            ("fmts_remedies_lf", "ml/src/fmts_remedies.py"),
            ("features_lf", "ml/src/features.py"),
            ("config_lf", "experiments/fmts_review.json"),
        )
    }
    jobs, inputs, diagnostics = [], {}, {}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prism-xplat-") as scratch:
        if args.dataset in ("esa", "both"):
            zenodo = args.zenodo_zip.resolve() if args.zenodo_zip else None
            frame, official, verified, diagnostics = esa_inputs(zenodo, Path(scratch))
            inputs["input_sha256"] = verified
            inputs["esa_features"] = feature_hashes(frame)
            inputs["official_features"] = feature_hashes(official)
            for label, seed, ids, transfer in esa_jobs(frame, official, cfg):
                jobs.append((label, seed, frame, ids, transfer, None))
        if args.dataset in ("simulation", "both"):
            for label, seed, sim_args in simulation_jobs(cfg):
                jobs.append((label, seed, None, None, None, sim_args))
        common = (cfg, args.variant, args.n_jobs, keep)
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(fit_one, *job, *common) for job in jobs]
                results = [f.result() for f in futures]
        else:
            results = [fit_one(*job, *common) for job in jobs]
    runs = dict(sorted(results))
    hashes = {
        "variant": args.variant,
        "row_rate": xplat_fit.VARIANTS[args.variant]["row_rate"],
        "inputs": inputs,
        "archives": {
            name: {"archive_sha256": a["archive_sha256"], "array_sha256": a["array_sha256"]}
            for run_ in runs.values()
            for name, a in run_["archives"].items()
        },
        "selections": {
            label: {
                k: r["selection"][k]
                for k in ("decision_parameters", "old_mae_threshold", "platt", "decision_keys")
            }
            for label, r in runs.items()
        },
    }
    combined = hashlib.sha256(
        "".join(
            f"{k}={v['archive_sha256']};" for k, v in sorted(hashes["archives"].items())
        ).encode()
    ).hexdigest()
    report = {
        "description": (
            "Cross-platform deterministic FMTS variant (ml/src/xplat_fit.py). Additional fit; "
            "the frozen protocol and shipped archives are unchanged."
        ),
        "summary": {
            "variant": args.variant,
            "n_jobs": args.n_jobs,
            "archives": len(hashes["archives"]),
            "combined_archive_sha256": combined,
            "esa_feature_sha256": inputs.get("esa_features", {}).get("canonical_float32_sha256"),
            "headline": headline(runs),
            "simulation": simulation_summary(runs),
            "wall_seconds": round(time.perf_counter() - started, 1),
        },
        "hashes": hashes,
        "diagnostics": diagnostics,
        "environment": environment,
        "source_sha256": sources,
        "runs": {
            label: {
                "fit_seconds": r["fit_seconds"],
                "selection": r["selection"],
                "metrics": {k: v["metrics"] for k, v in r["archives"].items()},
            }
            for label, r in runs.items()
        },
    }
    write_json(args.report, clean(report))
    print(f"Report: {args.report}")
    print(f"{len(hashes['archives'])} archives, combined SHA-256 {combined}")
    return 0


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}/{k}", v, out)
    else:
        out[prefix] = value
    return out


def max_differences(left_dir, right_dir, archive, names):
    out = {}
    with (
        np.load(Path(left_dir) / f"{archive}_predictions.npz") as a,
        np.load(Path(right_dir) / f"{archive}_predictions.npz") as b,
    ):
        for name in names:
            x, y = a[name], b[name]
            if x.shape != y.shape:
                out[name] = {"shape_differs": True}
                continue
            unequal = ~((x == y) | (np.isnan(x) & np.isnan(y)) if x.dtype.kind == "f" else x == y)
            delta = np.abs(x.astype(float) - y.astype(float))
            out[name] = {
                "elements_differing": int(unequal.sum()),
                "max_abs_difference": float(np.nanmax(delta)) if delta.size else 0.0,
            }
    return out


def compare(args):
    left, right = read_json(args.left)["hashes"], read_json(args.right)["hashes"]
    if args.common_only:
        for section in ("archives", "selections"):
            shared = left[section].keys() & right[section].keys()
            for side in (left, right):
                side[section] = {k: v for k, v in side[section].items() if k in shared}
        for side, other in ((left, right), (right, left)):
            side["inputs"] = {k: v for k, v in side["inputs"].items() if k in other["inputs"]}
    a, b = flatten("", left, {}), flatten("", right, {})
    differing = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    archives = sorted(left["archives"].keys() | right["archives"].keys())
    same_archives = [
        name
        for name in archives
        if left["archives"].get(name, {}).get("archive_sha256")
        == right["archives"].get(name, {}).get("archive_sha256")
    ]
    result = {
        "left": str(args.left),
        "right": str(args.right),
        "hash_fields": len(a.keys() | b.keys()),
        "differing_fields": len(differing),
        "archives": len(archives),
        "identical_archives": len(same_archives),
        "differing": differing[: args.limit],
    }
    if args.left_dir and args.right_dir:
        details = {}
        for name in archives:
            if name in same_archives:
                continue
            la = left["archives"].get(name, {}).get("array_sha256", {})
            ra = right["archives"].get(name, {}).get("array_sha256", {})
            names = sorted(k for k in la.keys() & ra.keys() if la[k] != ra[k])
            details[name] = max_differences(args.left_dir, args.right_dir, name, names)
        result["array_differences"] = details
        maxima = [
            v["max_abs_difference"]
            for d in details.values()
            for v in d.values()
            if "max_abs_difference" in v
        ]
        result["max_abs_difference"] = max(maxima) if maxima else 0.0
    if args.output:
        write_json(args.output, clean(result))
    print(
        f"{result['identical_archives']}/{result['archives']} archives identical; "
        f"{result['differing_fields']}/{result['hash_fields']} hash fields differ"
    )
    for key in differing[:20]:
        print("  differs:", key)
    return 0 if not differing else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", choices=("esa", "simulation", "both"), default="both")
    r.add_argument("--variant", default="pcg64_rows", choices=("pcg64_rows", "nosample"))
    r.add_argument("--n-jobs", type=int, default=1, help="XGBoost threads per fit")
    r.add_argument("--workers", type=int, default=1, help="Processes running fits in parallel")
    r.add_argument("--zenodo-zip", type=Path, help="Extract the verified Kelvins inputs")
    r.add_argument("--output-dir", type=Path, help="Keep the archives in this new directory")
    r.add_argument("--report", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--left", type=Path, required=True)
    c.add_argument("--right", type=Path, required=True)
    c.add_argument("--left-dir", type=Path)
    c.add_argument("--right-dir", type=Path)
    c.add_argument("--output", type=Path)
    c.add_argument("--limit", type=int, default=500)
    c.add_argument(
        "--common-only", action="store_true", help="Compare only runs present in both reports"
    )
    args = parser.parse_args()
    return run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
