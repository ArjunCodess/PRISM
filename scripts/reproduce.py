"""Verify the release and replay the ESA analyses and selector from saved predictions."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPLAYS = (
    ("atom_shift", 1e-12, ()),
    ("review_budget", 0.0, ()),
    # The selector rounds its report to ten decimal places before serialization.
    ("selector", 0.0, ("--config", "experiments/selector_config.json", "--stage", "report")),
)


def first_difference(
    expected: Any, actual: Any, *, tolerance: float, path: str = "$"
) -> str | None:
    """Return the first differing JSON location, with exact types and report structure."""
    if type(expected) is not type(actual):
        return path
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            key = min(expected.keys() ^ actual.keys())
            return f"{path}.{key}"
        pairs = ((f"{path}.{key}", value, actual[key]) for key, value in expected.items())
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return path
        pairs = ((f"{path}[{i}]", value, actual[i]) for i, value in enumerate(expected))
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, rel_tol=tolerance, abs_tol=tolerance):
            return path
        return None
    else:
        return None if expected == actual else path

    for child_path, left, right in pairs:
        difference = first_difference(left, right, tolerance=tolerance, path=child_path)
        if difference is not None:
            return difference
    return None


def main() -> int:
    verification = subprocess.run(
        [sys.executable, "-B", "scripts/verify_release.py", "--strict"], cwd=ROOT, check=False
    )
    if verification.returncode:
        return verification.returncode

    failed = False
    with TemporaryDirectory(prefix="prism-replay-") as directory:
        for name, tolerance, options in REPLAYS:
            report = f"experiments/{name}.json"
            output = Path(directory) / f"{name}.json"
            replay = subprocess.run(
                [sys.executable, "-B", f"ml/src/{name}.py", *options, "--output", str(output)],
                cwd=ROOT,
                check=False,
            )
            if replay.returncode:
                print(f"FAIL: {name} exited with status {replay.returncode}", file=sys.stderr)
                failed = True
                continue
            try:
                expected = json.loads((ROOT / report).read_text(encoding="utf-8"))
                actual = json.loads(output.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"FAIL: {report}: {exc}", file=sys.stderr)
                failed = True
                continue
            difference = first_difference(expected, actual, tolerance=tolerance)
            if difference is not None:
                print(f"FAIL: {report} differs at {difference}", file=sys.stderr)
                failed = True
            else:
                print(f"replay matched: {report}", flush=True)
    if not failed:
        print(
            "Floor audit hash and refit reports checked offline. Reruns require raw inputs.",
            flush=True,
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
