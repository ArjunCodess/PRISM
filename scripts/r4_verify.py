"""Hash and verify the round 4 artifacts, offline (``docs/R4_REPRODUCTION.md``).

    python scripts/r4_verify.py --strict        # release gate
    python scripts/r4_verify.py --write-index   # record new artifacts
    python scripts/r4_verify.py --compare LEFT RIGHT [--require decision]

The default check fails on a modified or missing indexed file and on an inconsistent split
manifest; ``--strict`` also fails on files that are not indexed, that git would ignore, or
when there is no index. ``--compare`` reports exact equality, numerical tolerance and
decision equality separately for two trees with the repository layout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import r4_provenance as prov  # noqa: E402

LEVELS = {"exact": "exact", "tolerance": "within_tolerance", "decision": "decision_equal"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="also fail on unindexed files")
    mode.add_argument("--write-index", action="store_true", help=f"write {prov.INDEX_PATH}")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    parser.add_argument(
        "--accept-changes",
        action="store_true",
        help="with --write-index: allow recorded entries to change or disappear",
    )
    parser.add_argument("--atol", type=float, default=prov.DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=prov.DEFAULT_RTOL)
    parser.add_argument("--require", choices=sorted(LEVELS), default="exact")
    parser.add_argument("--output", type=Path, help="with --compare: write the full report")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.compare:
            left, right = (path.resolve() for path in args.compare)
            for path in (left, right):
                if not (path / prov.R4_DIR).is_dir():
                    raise prov.ProvenanceError(f"{path.name} holds no {prov.R4_DIR}")
            result = prov.compare_trees(left, right, args.atol, args.rtol)
            for line in prov.summarize_comparison(result):
                print(line)
            if args.output:
                args.output.write_bytes(prov.canonical_json_bytes(result))
            return int(not result[LEVELS[args.require]])
        if args.write_index:
            diff = prov.write_index(root, args.accept_changes)
            for kind, items in diff.items():
                for item in items:
                    print(f"{kind}: {item}")
            index = prov.read_json(root / prov.INDEX_PATH)
            for item in prov.git_ignored(root, list(index["files"])):
                print(f"WARNING: ignored by git, a fresh clone will lack it: {item}")
            print(f"wrote {prov.INDEX_PATH} with {len(index['files'])} files")
            return 0
        errors, warnings = prov.verify(root, strict=args.strict)
        pending = prov.pending_packages(prov.discover(root))
    except prov.ProvenanceError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for warning in warnings:
        print(f"WARNING: {warning}")
    sys.stdout.flush()  # keep failures after the listing when piped
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    for name in pending:
        print(f"pending: {name}")
    if not errors:
        count = len(prov.read_json(root / prov.INDEX_PATH)["files"]) if not warnings else None
        print(f"r4 verify passed{'' if count is None else f': {count} indexed files'}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
