"""Write the high-risk alert audit, or check that the written files reproduce byte for byte.

Reads only the saved selector arrays in ``ml/artifacts/selector``; no model is refitted.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# One BLAS thread, so that matrix products sum in a fixed order on every run.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import alert_audit  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild in memory and fail if any written file differs",
    )
    args = parser.parse_args(argv)
    files = alert_audit.outputs(*alert_audit.build())
    if args.check:
        stale = [
            path
            for path, text in files.items()
            if not path.exists() or path.read_bytes() != text.encode("utf-8")
        ]
        for path in stale:
            print(f"differs: {path.relative_to(ROOT).as_posix()}")
        if stale:
            return 1
        print(f"reproduced {len(files)} files byte for byte")
        return 0
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        print(f"wrote {path.relative_to(ROOT).as_posix()} ({len(text.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
