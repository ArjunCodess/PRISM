"""Audit the post-hoc review-queue contrast and final target timing from saved forecasts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import r4_inference as replay  # noqa: E402

np = replay.np
M = replay.M

PROCEDURES = ("persistence", "snapshot_model", "history_ranking")


def audit(*, check_raw=False):
    data = replay.load_predictions()
    replay.load_labels(data)
    times = replay.read_npz(replay.HISTORY_DIR / "labels.npz")
    raw = {}
    if check_raw:
        from scripts.r4_refit import check_raw as check_raw_hashes
        from scripts.r4_refit import recorded_raw_hashes

        check_raw_hashes(ROOT / "data/raw", recorded_raw_hashes(ROOT))
        raw = {
            "development": replay.r4_data.load_development().labels,
            "official": replay.r4_data.load_official_labels(purpose="evaluation"),
        }
    report = {}
    for population, block in data.items():
        y, fold = block["y"], block["fold"]
        procedures = block["procedures"]
        alerted = M.is_high(procedures["persistence"]["raw"])
        key = f"{population}_event_id"
        replay.require(
            np.array_equal(times[key], block["event_id"]),
            f"{population}: timing and forecasts list different events",
        )
        tca = times[f"{population}_target_time_to_tca"]
        if check_raw:
            replay.require(
                all(
                    np.array_equal(a, b)
                    for a, b in (
                        (raw[population].event_id, block["event_id"]),
                        (raw[population].final_risk, y),
                        (raw[population].target_time_to_tca, tca),
                    )
                ),
                f"{population}: raw and recorded target labels differ",
            )
        before = tca >= 0
        replay.require(np.isfinite(tca).all(), f"{population}: missing target time")
        slots_by_fold = {int(f): int(M.review_count((fold == f).sum())) for f in np.unique(fold)}
        queues, filtered_found = {}, {}
        for name in PROCEDURES:
            score = procedures[name]["ranking"]
            review = M.review_found(y, score, fold)
            filtered_found[name] = M.review_found(y[before], score[before], fold[before])["found"]
            already_alerted = M.review_found(np.where(alerted, y, -30), score, fold)["found"]
            queues[name] = {
                "found": review["found"],
                "already_alerted": already_alerted,
                "previously_unalerted": review["found"] - already_alerted,
            }
        losses = {}
        for name, forecasts in procedures.items():
            pred = forecasts["challenge"]
            losses[name] = {
                "all": M.esa_loss(y, pred),
                "nonnegative_target_time": M.esa_loss(y[before], pred[before]),
            }
        report[population] = {
            "alerts": int(alerted.sum()),
            "slots": sum(slots_by_fold.values()),
            "alerts_and_slots_by_fold": {
                int(f): [int(alerted[fold == f].sum()), slots] for f, slots in slots_by_fold.items()
            },
            "review_rankings": queues,
            "found_nonnegative_target_time": filtered_found,
            "history_minus_persistence": {
                stratum: queues["history_ranking"][stratum] - queues["persistence"][stratum]
                for stratum in queues["history_ranking"]
            },
            "negative_target_time": int((~before).sum()),
            "negative_target_time_high": int(block["high"][~before].sum()),
            "target_time_range_days": [float(tca.min()), float(tca.max())],
            "losses": losses,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a JSON copy")
    parser.add_argument(
        "--check-raw", action="store_true", help="also verify archived target labels"
    )
    args = parser.parse_args()
    payload = json.dumps(audit(check_raw=args.check_raw), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
