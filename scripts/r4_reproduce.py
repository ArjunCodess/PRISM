"""Replay every available round 4 package offline (``docs/R4_REPRODUCTION.md``).

    python scripts/r4_reproduce.py --check               # hashes, then every package's --check
    python scripts/r4_reproduce.py --check --allow-raw   # also replays that need data/raw
    python scripts/r4_reproduce.py --list                # discovered and pending packages

Packages are found, not listed here. The replay needs no raw data and no network: each package
runs under a guard that refuses both. It fails if a package fails, lacks ``--check``, reads
raw data without declaring ``check_needs_raw``, or changes a round 4 artifact or released
evidence. A declared package is listed as not replayed.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import r4_provenance as prov  # noqa: E402


def describe(packages, root) -> list[str]:
    """Human-readable state of every discovered and expected package."""
    owners = {rel: prov.owner(rel, packages, root) for rel in prov.artifact_files(root)}
    lines = []
    for package in packages:
        count = sum(name == package.name for name in owners.values())
        if package.script is None:
            state = "module only, no entry point"
        elif package.problems:
            state = f"does not follow the convention: {'; '.join(package.problems)}"
        else:
            state = "ready"
        lines.append(f"package {package.name}: {state} ({count} artifacts)")
    lines += [f"pending: {name}" for name in prov.pending_packages(packages)]
    lines += [
        f"unclaimed artifact, hashed but replayed by no package: {rel}"
        for rel, name in owners.items()
        if name == "unclaimed"
    ]
    return lines


def select(packages, names):
    unknown = set(names) - {p.name for p in packages}
    if unknown:
        raise prov.ProvenanceError(f"unknown packages: {sorted(unknown)}")
    return [p for p in packages if not names or p.name in names]


def check(
    root: Path, jobs: int, only=(), require=(), timeout=None, allow_raw=False
) -> tuple[list[str], list]:
    """Returns (failures, per-package results). Output is printed in discovery order."""
    packages = prov.discover(root)
    for line in describe(packages, root):
        print(line)
    errors, warnings = prov.verify(root, strict=False)
    for warning in warnings:
        print(f"WARNING: {warning}")
    failures = [f"verify: {error}" for error in errors]
    runnable = []
    for package in select(packages, only):
        if package.script is None:
            continue
        if package.check_args is None:
            failures.append(f"{package.name}: {'; '.join(package.problems)}")
        elif package.check_needs_raw and not allow_raw:
            print(f"NOT REPLAYED {package.name}: declares that --check needs data/raw")
        else:
            runnable.append(package)
    present = {p.name for p in runnable}
    failures += [f"{name}: required but not available" for name in require if name not in present]

    history = prov.historical_digests(root)
    before = prov.build_index(root) if not errors else None

    def run(package):
        return prov.run_guarded(
            root / package.script,
            package.check_args,
            root=root,
            allow_raw=allow_raw,
            timeout=timeout,
        )

    results = []
    with ThreadPoolExecutor(max_workers=max(1, min(jobs, prov.MAX_PROCESSES))) as pool:
        for package, result in zip(runnable, pool.map(run, runnable), strict=True):
            status = result["returncode"]
            print(f"--- {package.name} --check: exit {status}, {result['wall_seconds']} s")
            print(result["output"], end="")
            if any(v.startswith("raw:") for v in result["violations"]):
                failures.append(
                    f"{package.name}: --check reads data/raw, so it cannot replay offline"
                )
            elif status != 0:
                failures.append(f"{package.name}: --check exit {status}")
            results.append((package.name, result))

    failures += [
        f"released evidence changed during replay: {rel}"
        for rel in prov.changed_keys(history, prov.historical_digests(root))
    ]
    if before is not None:
        diff = prov.diff_index(before, prov.build_index(root))
        failures += [
            f"--check changed an artifact ({kind}): {item}"
            for kind, items in diff.items()
            for item in items
        ]
    return failures, results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="replay from saved arrays")
    mode.add_argument("--list", action="store_true", help="show packages and exit")
    parser.add_argument(
        "--allow-raw", action="store_true", help="let --check read data/raw (not offline)"
    )
    parser.add_argument("--jobs", type=int, default=1, help="concurrent packages, at most 2")
    parser.add_argument("--only", nargs="*", default=[], help="replay these packages")
    parser.add_argument("--require", nargs="*", default=[], help="fail if one is not available")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds per package")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.list:
            for line in describe(prov.discover(root), root):
                print(line)
            return 0
        failures, results = check(
            root, args.jobs, args.only, args.require, args.timeout, args.allow_raw
        )
    except prov.ProvenanceError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    sys.stdout.flush()  # keep failures after the listing when piped
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if not failures:
        replayed = ", ".join(name for name, _ in results) or "none yet"
        kind = "replay with raw data" if args.allow_raw else "offline replay"
        print(f"r4 {kind} passed; packages replayed: {replayed}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
