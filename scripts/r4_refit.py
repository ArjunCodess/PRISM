"""Refit the round 4 packages: synthetic smoke fixtures, or a full raw-data run.

    python scripts/r4_refit.py --smoke
    python scripts/r4_refit.py --local [--zenodo-zip ZIP] [--output-dir NEW_DIR]

``--smoke`` needs no raw data. It runs the evaluation contract on ``synthetic_population``
and every package that has ``--smoke``. ``--local`` checks the three raw input hashes, checks
the split manifest against a rebuild, runs every package's ``--local`` in order and reports
how the artifacts differ from those on disk before the run. Both record time, memory, package
versions, CPU and disk use in ``experiments/r4/environment.json``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import r4_provenance as prov  # noqa: E402

ZENODO = "zenodo_4463683.zip"
ZENODO_MEMBERS = "Collision Avoidance Challenge - Dataset/kelvins_competition_data"
SMOKE_EVENTS = 400


def contract_fixture(seed_key: str = "smoke") -> str:
    """Persistence through the outer-fold and official runners on invented data, twice."""
    import r4_data
    import r4_metrics
    import r4_protocol

    seed = r4_protocol.load_protocol()["seeds"]["master"]

    def once() -> dict:
        stream = prov.rng_stream(seed, seed_key)
        development_seed, official_seed = (int(v) for v in stream.integers(0, 2**31, 2))
        development = r4_data.synthetic_population(SMOKE_EVENTS, development_seed)
        official = r4_data.official_histories_from_frame(
            r4_data.synthetic_cdm_frame(SMOKE_EVENTS // 2, official_seed)
        )
        candidate = r4_protocol.Persistence()
        outer = r4_protocol.run_outer_cv(candidate, development)
        transfer = r4_protocol.run_official(candidate, development, official)
        summary = r4_metrics.score_records(outer, development.labels)["persistence"]
        frame = r4_protocol.records_frame(outer + transfer)
        columns = ("event_id", "outer_fold", "raw_forecast", "challenge_forecast")
        return {
            "events": len(development),
            "positives": summary["positives"],
            "records": {c: prov.array_record(frame[c].to_numpy()) for c in columns},
            "history_sha256": r4_data.history_digest(development.histories),
        }

    first = once()
    if once() != first:
        raise SystemExit("r4 smoke: the synthetic fixture is not deterministic")
    if first["positives"] < 1:
        raise SystemExit("r4 smoke: the synthetic fixture has no high-risk event")
    digest = prov.sha256(prov.canonical_json_bytes(first))
    print(f"contract fixture: {first['events']} synthetic events, digest {digest}")
    return digest


def recorded_raw_hashes(root: Path) -> dict[str, str]:
    """The three raw inputs of the existing provenance; splits.json must agree."""
    recorded = prov.read_json(root / prov.RAW_PROVENANCE)
    if set(recorded) != set(prov.RAW_FILES):
        raise prov.ProvenanceError("raw provenance does not list exactly the three raw inputs")
    if prov.read_json(root / prov.SPLITS)["raw_sha256"] != recorded:
        raise prov.ProvenanceError("splits.json and the raw provenance disagree")
    return recorded


def check_raw(raw_dir: Path, recorded: dict[str, str]) -> None:
    for name in prov.RAW_FILES:
        path = raw_dir / name
        if not path.is_file():
            raise prov.ProvenanceError(f"missing raw input data/raw/{name}")
        if prov.file_sha256(path) != recorded[name]:
            raise prov.ProvenanceError(f"SHA-256 mismatch for data/raw/{name}")


def materialise_raw(zenodo_zip: Path, raw_dir: Path, recorded: dict[str, str]) -> None:
    """Fill ``data/raw`` from the verified Zenodo ZIP. Existing files are never replaced."""
    if prov.file_sha256(zenodo_zip) != recorded[ZENODO]:
        raise prov.ProvenanceError("SHA-256 mismatch for the supplied Zenodo ZIP")
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zenodo_zip) as archive:
        for name in prov.RAW_FILES:
            destination = raw_dir / name
            if destination.exists():
                continue
            if name == ZENODO:
                shutil.copyfile(zenodo_zip, destination)
                continue
            with archive.open(f"{ZENODO_MEMBERS}/{name}") as source:
                with destination.open("wb") as target:
                    shutil.copyfileobj(source, target)


def copy_artifacts(root: Path, destination: Path) -> None:
    for rel in prov.artifact_files(root):
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, target)


class Run:
    """Steps of one refit: each in a guarded process, logged, timed and measured."""

    def __init__(self, root: Path, timeout: float | None, logs: Path | None):
        self.root, self.timeout, self.logs = root, timeout, logs
        self.steps: list[dict] = []
        self.failures: list[str] = []
        self.start = time.perf_counter()

    def step(self, name: str, script: Path, args, allow_raw: bool) -> bool:
        print(f"--- {name}", flush=True)
        result = prov.run_guarded(
            script, tuple(args), root=self.root, allow_raw=allow_raw, timeout=self.timeout
        )
        output = result.pop("output")
        status = result.pop("returncode")
        print(output, end="")
        print(f"--- {name}: exit {status}, {result['wall_seconds']} s", flush=True)
        if self.logs:
            self.logs.mkdir(parents=True, exist_ok=True)
            (self.logs / f"{name.replace(' ', '_')}.log").write_text(output, encoding="utf-8")
        self.steps.append({"name": name, "exit": status, **result})
        if status != 0:
            self.failures.append(f"{name}: exit {status}")
        return status == 0

    def skip(self, name: str, reason: str) -> None:
        print(f"skip {name}: {reason}")
        self.steps.append({"name": name, "skipped": reason})

    def record(self, mode: str, path: Path) -> dict:
        peaks = [s["peak_memory_mb"] for s in self.steps if s.get("peak_memory_mb")]
        record = prov.environment_record(self.root) | {
            "mode": mode,
            "passed": not self.failures,
            "wall_seconds": round(time.perf_counter() - self.start, 3),
            "peak_memory_mb": max(peaks, default=None),
            "steps": self.steps,
            "pending_packages": prov.pending_packages(prov.discover(self.root)),
        }
        prov.update_environment(path, mode, record)
        return record


def smoke(run: Run, only) -> None:
    before = prov.build_index(run.root)
    run.step("contract fixture", Path(__file__).resolve(), ["--contract-fixture"], False)
    for package in prov.discover(run.root):
        if only and package.name not in only:
            continue
        if package.script is None or package.smoke_args is None:
            run.skip(f"{package.name} smoke", "no --smoke entry point")
            continue
        run.step(f"{package.name} smoke", run.root / package.script, package.smoke_args, False)
    diff = prov.diff_index(before, prov.build_index(run.root))
    run.failures += [f"smoke changed an artifact: {item}" for v in diff.values() for item in v]


def local(run: Run, only, zenodo_zip: Path | None, output_dir: Path | None, atol, rtol) -> None:
    root, raw_dir = run.root, run.root / "data/raw"
    recorded = recorded_raw_hashes(root)
    if zenodo_zip:
        materialise_raw(zenodo_zip.resolve(), raw_dir, recorded)
    check_raw(raw_dir, recorded)
    print("raw inputs match the recorded SHA-256")
    with tempfile.TemporaryDirectory(prefix="r4-before-") as directory:
        before = Path(directory)
        copy_artifacts(root, before)
        if not run.step("prepare check", root / "scripts/r4_prepare.py", ["--check"], True):
            return
        failed: set[str] = set()
        for package in prov.discover(root):
            if only and package.name not in only:
                continue
            name = f"{package.name} local"
            if package.script is None:
                run.skip(name, "module only, no entry point")
            elif failed & set(package.after):
                run.skip(name, "a package it depends on failed")
                failed.add(package.name)
            elif package.local_args is None:
                if package.local_declared_none:
                    run.skip(name, "declared as derived, nothing to refit")
                else:
                    run.failures.append(f"{name}: no --local entry point")
                    failed.add(package.name)
            elif not run.step(name, root / package.script, package.local_args, True):
                failed.add(package.name)
        check_raw(raw_dir, recorded)
        comparison = prov.compare_trees(before, root, atol, rtol)
    print("against the artifacts present before this run:")
    for line in prov.summarize_comparison(comparison):
        print(line)
    if output_dir:
        (output_dir / "comparison.json").write_bytes(prov.canonical_json_bytes(comparison))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="synthetic fixtures only")
    mode.add_argument("--local", "--full", action="store_true", help="full run from raw data")
    mode.add_argument("--contract-fixture", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--only", nargs="*", default=[], help="run these packages")
    parser.add_argument("--zenodo-zip", type=Path, help="with --local: fill data/raw from it")
    parser.add_argument("--output-dir", type=Path, help="new folder for logs and artifacts")
    parser.add_argument("--environment", type=Path, help="default experiments/r4/environment.json")
    parser.add_argument("--atol", type=float, default=prov.DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=prov.DEFAULT_RTOL)
    parser.add_argument("--timeout", type=float, help="seconds per step")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.contract_fixture:
        contract_fixture()
        return 0
    root = args.root.resolve()
    output = args.output_dir.resolve() if args.output_dir else None
    environment = args.environment or root / prov.ENVIRONMENT_PATH
    mode_name = "smoke" if args.smoke else "local"
    try:
        if output:
            if output.is_dir() and any(output.iterdir()):
                raise prov.ProvenanceError("--output-dir must be new or empty")
            if output.is_relative_to(root / "ml/artifacts") or output.is_relative_to(
                root / prov.R4_DIR
            ):
                raise prov.ProvenanceError("--output-dir must be outside the artifact folders")
            output.mkdir(parents=True, exist_ok=True)
        unknown = set(args.only) - {p.name for p in prov.discover(root)}
        if unknown:
            raise prov.ProvenanceError(f"unknown packages: {sorted(unknown)}")
        history = prov.historical_digests(root)
        run = Run(root, args.timeout, output / "logs" if output else None)
        if args.smoke:
            smoke(run, args.only)
        else:
            local(run, args.only, args.zenodo_zip, output, args.atol, args.rtol)
        run.failures += [
            f"released evidence changed: {rel}"
            for rel in prov.changed_keys(history, prov.historical_digests(root))
        ]
        record = run.record(mode_name, environment)
        if output:
            (output / "environment.json").write_bytes(prov.canonical_json_bytes(record))
            copy_artifacts(root, output / "artifacts")
    except prov.ProvenanceError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for name in record["pending_packages"]:
        print(f"pending: {name}")
    if record["differs_from_pins"]:
        print(f"WARNING: packages differ from the pins: {sorted(record['differs_from_pins'])}")
    sys.stdout.flush()  # keep failures after the listing when piped
    for failure in run.failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if not run.failures:
        print(f"r4 {mode_name} passed in {record['wall_seconds']} s")
    return int(bool(run.failures))


if __name__ == "__main__":
    raise SystemExit(main())
