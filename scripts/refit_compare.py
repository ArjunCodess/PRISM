"""Refit the frozen FMTS protocol and compare its prediction archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import distributions
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "ml/artifacts"
REFERENCE = ARTIFACTS / "fmts_review"
CONFIG = ROOT / "experiments/fmts_review.json"
ZENODO = "zenodo_4463683.zip"
MEMBERS = "Collision Avoidance Challenge - Dataset/kelvins_competition_data"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source_hashes(paths):
    raw, normalized = {}, {}
    for name, path in paths.items():
        content = path.read_bytes()
        raw[name] = hashlib.sha256(content).hexdigest()
        normalized[name] = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
    return raw, normalized


def verify_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def prepare_inputs(work, expected, zenodo_zip):
    if zenodo_zip is None:
        return ROOT, {
            name: verify_hash(ROOT / "data/raw" / name, digest) for name, digest in expected.items()
        }

    verified = {ZENODO: verify_hash(zenodo_zip, expected[ZENODO])}
    input_root = work / "inputs"
    raw = input_root / "data/raw"
    raw.mkdir(parents=True)
    with ZipFile(zenodo_zip) as archive:
        for name in ("train_data.zip", "test_data.csv"):
            destination = raw / name
            with archive.open(f"{MEMBERS}/{name}") as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            verified[name] = verify_hash(destination, expected[name])

    # The frozen runner also reads the official labels from the original ZIP.
    if os.name == "nt":
        try:
            os.link(zenodo_zip, raw / ZENODO)
        except OSError:
            shutil.copyfile(zenodo_zip, raw / ZENODO)
    else:
        (raw / ZENODO).symlink_to(zenodo_zip)
    (input_root / "ml/artifacts").mkdir(parents=True)
    shutil.copyfile(
        ARTIFACTS / "split_manifest.json", input_root / "ml/artifacts/split_manifest.json"
    )
    (input_root / "ml/src").mkdir()
    shutil.copyfile(ROOT / "ml/src/fmts_remedies.py", input_root / "ml/src/fmts_remedies.py")
    return input_root, verified


def fit(dataset, output, input_root):
    sys.path.insert(0, str(ROOT / "ml/src"))
    import fmts_review

    fmts_review.ROOT = input_root
    fmts_review.OUT = output
    sys.argv = [str(Path(fmts_review.__file__)), "--dataset", dataset, "--config", str(CONFIG)]
    fmts_review.main()


def compare_arrays(reference, candidate):
    errors = []
    differences = {}
    with (
        np.load(reference, allow_pickle=False) as before,
        np.load(candidate, allow_pickle=False) as after,
    ):
        if set(before.files) != set(after.files):
            errors.append(
                f"array names differ (missing {sorted(set(before.files) - set(after.files))}, "
                f"unexpected {sorted(set(after.files) - set(before.files))})"
            )
        for name in sorted(set(before.files) & set(after.files)):
            left, right = before[name], after[name]
            same_shape = left.shape == right.shape
            same_values = same_shape and np.array_equal(left, right, equal_nan=True)
            if same_values and left.dtype == right.dtype:
                continue
            if name in {"event_id", "y"}:
                errors.append(f"{name} differs")
            maximum = None
            if same_shape and left.size:
                unequal = ~(np.equal(left, right) | (np.isnan(left) & np.isnan(right)))
                if unequal.any():
                    delta = np.abs(left[unequal].astype(float) - right[unequal].astype(float))
                    if np.isfinite(delta).all():
                        maximum = float(delta.max())
                else:
                    maximum = 0.0
            differences[name] = {
                "reference_dtype": str(left.dtype),
                "refit_dtype": str(right.dtype),
                "reference_shape": list(left.shape),
                "refit_shape": list(right.shape),
                "max_abs_difference": maximum,
            }
        count = len(before.files)

    level = "different"
    if not errors and not differences:
        level = "byte-identical" if sha256(reference) == sha256(candidate) else "arrays equal"
    return {
        "level": level,
        "array_count": count,
        "array_differences": differences,
        "errors": errors,
    }


def metric_changes(before, after, path=""):
    if isinstance(before, dict) and isinstance(after, dict):
        changes = {}
        for name in sorted(before.keys() | after.keys()):
            changes.update(metric_changes(before.get(name), after.get(name), f"{path}/{name}"))
        return changes
    if before == after:
        return {}
    return {
        path: {
            "reference": before,
            "refit": after,
            "delta": after - before
            if type(before) in (int, float) and type(after) in (int, float)
            else None,
        }
    }


def compare_outputs(reference, outputs, high_threshold):
    expected = {path.name: path for path in reference.glob("*_predictions.npz")}
    actual = {path.name: path for output in outputs for path in output.glob("*_predictions.npz")}
    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    errors = [f"missing archive: {name}" for name in missing]
    errors.extend(f"unexpected archive: {name}" for name in unexpected)
    archives = {}
    for name in sorted(expected.keys() & actual.keys()):
        before, after = expected[name], actual[name]
        result = compare_arrays(before, after)
        errors.extend(f"{name}: {error}" for error in result["errors"])
        label, split = name.removesuffix("_predictions.npz").rsplit("_", 1)
        report_name = f"{label}.json"
        before_report = read_json(before.with_name(report_name))
        after_report = read_json(after.with_name(report_name))
        before_selection = before_report["selection"]
        after_selection = after_report["selection"]
        keys = ("decision_parameters", "old_mae_threshold")
        result["selected_policy_matches"] = all(
            before_selection[k] == after_selection[k] for k in keys
        )
        result["selected_policy_changes"] = metric_changes(
            {k: before_selection[k] for k in keys}, {k: after_selection[k] for k in keys}
        )
        before_eval = before_report["evaluations"][split]
        after_eval = after_report["evaluations"][split]
        result["metric_changes"] = metric_changes(before_eval, after_eval)
        with (
            np.load(before, allow_pickle=False) as left,
            np.load(after, allow_pickle=False) as right,
        ):
            result["high_calls_match_by_model"] = {
                model: model in left.files
                and model in right.files
                and np.array_equal(left[model] >= high_threshold, right[model] >= high_threshold)
                for model in sorted(before_eval["models"].keys() | after_eval["models"].keys())
            }
        archives[name] = result

    return {
        "expected_archives": len(expected),
        "compared_archives": len(archives),
        "compared_arrays": sum(item["array_count"] for item in archives.values()),
        "levels": dict(Counter(item["level"] for item in archives.values())),
        "errors": errors,
        "archives": archives,
    }


def cpu_model():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zenodo-zip", type=Path, help="Extract the verified Kelvins inputs from this ZIP"
    )
    parser.add_argument("--output-dir", type=Path, help="Keep work in this new directory")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--require-identical", action="store_true", help="Require byte-identical archives"
    )
    args = parser.parse_args()
    report_path = args.report.resolve()
    output = args.output_dir.resolve() if args.output_dir else None
    for path in (report_path, output):
        if path is not None and any(
            path.is_relative_to(protected)
            for protected in (ARTIFACTS.resolve(), (ROOT / "submissions").resolve())
        ):
            parser.error(f"refit output cannot be inside a protected directory: {path}")

    report = dict(
        command=[sys.executable, *sys.argv],
        python=sys.version,
        platform=platform.platform(),
        machine=platform.machine(),
        require_identical=args.require_identical,
    )
    stage = "configuration"
    dataset = None
    try:
        cfg = read_json(CONFIG)
        report.update(
            seeds=cfg["redraw_seeds"],
            paired_bootstrap_draws=cfg["bootstrap"],
            high_threshold=cfg["high_threshold"],
            cpu=cpu_model(),
            logical_cpus=os.cpu_count(),
            packages=dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
        )
        report["fit_source_hashes"], report["fit_source_hashes_lf"] = source_hashes(
            {
                "config_sha256": CONFIG,
                "source_sha256": ROOT / "ml/src/fmts_review.py",
                "remedies_sha256": ROOT / "ml/src/fmts_remedies.py",
            }
        )
        stage = "reference_archives"
        expected_archives = 1 + len(cfg["redraw_seeds"]) * (
            1
            + len(cfg["simulation"]["mechanisms"])
            * len(cfg["simulation"]["floor_rates"])
            * len(cfg["simulation"]["drift"])
        )
        if len(list(REFERENCE.glob("*_predictions.npz"))) != expected_archives:
            raise ValueError(
                f"expected {expected_archives} shipped prediction archives in {REFERENCE}"
            )

        stage = "input_archive"
        with tempfile.TemporaryDirectory(prefix="prism-refit-") as scratch:
            work = Path(scratch) if output is None else output
            if output is not None:
                work.mkdir(parents=True, exist_ok=False)
            zenodo_zip = args.zenodo_zip.resolve() if args.zenodo_zip else None
            provenance = read_json(REFERENCE / "input_provenance.json")
            input_root, report["input_sha256"] = prepare_inputs(work, provenance, zenodo_zip)
            stage = "fit"
            datasets = ("esa", "simulation")
            outputs = [work / name for name in datasets]
            with ProcessPoolExecutor(max_workers=2) as pool:
                jobs = {
                    name: pool.submit(fit, name, dest, input_root)
                    for name, dest in zip(datasets, outputs)
                }
                for dataset, job in jobs.items():
                    job.result()
            dataset = None
            stage = "compare_archives"
            report.update(compare_outputs(REFERENCE, outputs, cfg["high_threshold"]))
            stage = "cleanup"
    except (Exception, SystemExit) as error:
        report["failure"] = {
            "stage": stage,
            "type": type(error).__name__,
            "message": str(error),
        }
        if dataset is not None:
            report["failure"]["dataset"] = dataset
        traceback.print_exc()
    else:
        report["limitations"] = [
            "Each archive comparison uses the shipped FMTS reference and the same frozen protocol.",
            "Platform differences can reflect system libraries, CPU, and package builds.",
            "This run provides evidence only for the recorded environment.",
        ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=report_path.parent) as report_directory:
        temporary_report = Path(report_directory) / report_path.name
        temporary_report.write_text(payload, encoding="utf-8", newline="\n")
        temporary_report.replace(report_path)
    print(f"Report: {report_path}")
    if "failure" in report:
        return 1
    print(
        f"Compared {report['compared_archives']}/{report['expected_archives']} archives: "
        f"{report['levels']}"
    )
    strict_failure = (
        args.require_identical and report["levels"].get("byte-identical") != expected_archives
    )
    return int(bool(report["errors"]) or strict_failure)


if __name__ == "__main__":
    sys.exit(main())
