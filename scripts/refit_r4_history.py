"""Refit H2 and H3 on the protocol's repeated development partitions."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml/src"))

import numpy as np  # noqa: E402
import r4_cascade as C  # noqa: E402
import r4_data  # noqa: E402
import r4_history as H  # noqa: E402
import r4_metrics as M  # noqa: E402
import r4_protocol as P  # noqa: E402
from r4_provenance import canonical_json_bytes  # noqa: E402
from r4_refit import ROOT, check_raw, recorded_raw_hashes  # noqa: E402

_DEVELOPMENT = None


def fit_repeat(task):
    repeat, output = task
    global _DEVELOPMENT
    if _DEVELOPMENT is None:
        _DEVELOPMENT = r4_data.load_development()
    labels = _DEVELOPMENT.labels
    folds = P.repeated_folds(labels.event_id, labels.high, repeat)
    losses, found, selections, records = {}, {}, {}, []
    for candidate in (P.Persistence(), C.CascadeCandidate(), H.HistoryCandidate("ordered_history")):
        name = candidate.procedure
        predictions = P.run_outer_cv(candidate, _DEVELOPMENT, folds, f"repeat{repeat:02d}")
        aligned = M.align_records(predictions, labels, name)
        losses[name] = M.esa_loss(aligned["y"], aligned["challenge"])
        found[name] = M.review_found(aligned["y"], aligned["ranking"], aligned["fold"])["found"]
        selections[name] = [
            next(row.selected_config_id for row in predictions if row.outer_fold == fold)
            for fold in range(len(folds))
        ]
        records.extend(predictions)
    P.records_frame(records).to_csv(output / f"repeat{repeat:02d}.csv.gz", index=False)
    result = {
        "repeat": repeat,
        "loss": losses,
        "positives_found": found,
        "selected_configurations": selections,
        "h2_loss_delta": losses["ordered_history"] - losses[C.PRIMARY],
        "h3_found_delta": found["ordered_history"] - found["persistence"],
    }
    print(f"completed partition {repeat:02d}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="new directory for forecasts"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    check_raw(ROOT / "data/raw", recorded_raw_hashes(ROOT))
    args.output_dir.mkdir(parents=True)
    count = P.load_protocol()["repeated_partitions"]["count"]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(fit_repeat, ((repeat, args.output_dir) for repeat in range(count))))
    spread = {}
    for key in ("h2_loss_delta", "h3_found_delta"):
        values = np.array([run[key] for run in runs])
        spread[key] = {
            "min": float(values.min()),
            "median": float(np.median(values)),
            "max": float(values.max()),
            "sample_sd": float(values.std(ddof=1)),
            "negative": int((values < 0).sum()),
            "positive": int((values > 0).sum()),
            "zero": int((values == 0).sum()),
        }
    report = {
        "platform": platform.system(),
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")
        },
        "wall_seconds": round(time.monotonic() - start, 1),
        "spread": spread,
        "partitions": runs,
    }
    (args.output_dir / "summary.json").write_bytes(canonical_json_bytes(report))


if __name__ == "__main__":
    main()
