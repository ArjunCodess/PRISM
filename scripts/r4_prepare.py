"""Write or check the round 4 split manifest (``docs/R4_PROTOCOL.md``).

    .venv/r2/Scripts/python.exe scripts/r4_prepare.py           # write experiments/r4/splits.json
    .venv/r2/Scripts/python.exe scripts/r4_prepare.py --check   # verify it byte for byte

Both forms need the raw ESA files and also check the cohort counts, the raw file hashes, the
outer coverage and the reference persistence losses. Official labels are used for that last
check only, which is an evaluation.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import r4_data  # noqa: E402
import r4_metrics  # noqa: E402
import r4_protocol  # noqa: E402

ROUND1_PROVENANCE = ROOT / "ml/artifacts/fmts_review/input_provenance.json"


def require(condition, message):
    if not condition:
        raise SystemExit(f"r4_prepare: FAILED: {message}")


def prepare(raw_dir=r4_data.RAW_DIR):
    """Return the manifest bytes and the verified reference numbers."""
    protocol = r4_protocol.load_protocol()
    provenance = r4_data.raw_provenance(raw_dir)
    recorded = json.loads(ROUND1_PROVENANCE.read_text(encoding="utf-8"))
    require(provenance == recorded, "raw inputs differ from the recorded round 1 files")

    development = r4_data.load_development(protocol["horizon_days"], raw_dir)
    official = r4_data.load_official_histories(protocol["horizon_days"], raw_dir)
    persistence = r4_protocol.Persistence()
    local_records = r4_protocol.run_outer_cv(persistence, development)
    official_records = r4_protocol.run_official(persistence, development, official)
    official_labels = r4_data.align_labels(
        r4_data.load_official_labels(purpose="evaluation", raw_dir=raw_dir), official
    )

    numbers = {}
    for name, records, labels in (
        ("development", local_records, development.labels),
        ("official", official_records, official_labels),
    ):
        expected = protocol["populations"][name]
        summary = r4_metrics.score_records(records, labels)["persistence"]
        require(summary["n"] == expected["events"], f"{name}: {summary['n']} events")
        require(summary["positives"] == expected["high_risk"], f"{name}: high-risk count")
        reference = protocol["reference_checks"][f"{name}_persistence_esa_loss_3dp"]
        require(
            round(summary["esa_loss"], 3) == reference,
            f"{name}: persistence loss {summary['esa_loss']:.6f}, expected {reference}",
        )
        numbers[name] = {
            "events": summary["n"],
            "high_risk": summary["positives"],
            "persistence_esa_loss": round(summary["esa_loss"], 6),
            "persistence_found_at_budget": round(summary["review"]["found"], 6),
            "reviewed": summary["review"]["reviewed"],
        }

    manifest = r4_protocol.split_manifest(development, provenance)
    return r4_protocol.render_manifest(manifest), numbers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify without writing")
    parser.add_argument("--output", type=Path, default=r4_protocol.SPLITS_PATH)
    parser.add_argument("--raw-dir", type=Path, default=r4_data.RAW_DIR)
    args = parser.parse_args(argv)
    content, numbers = prepare(args.raw_dir)
    if args.check:
        require(args.output.is_file(), f"{args.output} does not exist")
        require(args.output.read_bytes() == content, f"{args.output} differs from a rebuild")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(content)
    for name, row in numbers.items():
        print(name, json.dumps(row, sort_keys=True))
    action = "checked" if args.check else "wrote"
    print(f"{action} {args.output} sha256={hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
