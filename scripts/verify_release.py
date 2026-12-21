"""Offline release gate for the recorded FMTS review evidence.

Default: verify, with no network, that every file listed in
``experiments/release_manifest.json`` exists and matches its SHA-256, that every
prediction array and report in ``ml/artifacts/fmts_review`` is covered, and that
the manifests already shipped with the evidence (``artifact_hashes.json``,
``table_manifest.json`` and ``paper/build_manifest.json``) match the files they
describe. It never downloads data, audits sources or refits models.

Line endings: text files are hashed after normalising CRLF to LF, so a Git
checkout with either ending gives the same digest. Manifests recorded on Windows
hash CRLF working-tree bytes, so for those entries either the LF or the CRLF form
of a text file is accepted. Binary files (npz, pdf, png, joblib) are hashed as is.

Use ``--write-manifest`` only to refresh the release manifest on purpose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "experiments/release_manifest.json"
EVIDENCE_DIR = "ml/artifacts/fmts_review"
SCHEMA = 1
TEXT_SUFFIXES = {".json", ".tex", ".bib", ".py", ".md", ".txt", ".yml", ".yaml", ".toml"}
PAPER_SOURCES = ("paper/main.tex", "paper/supplement.tex")
ANALYSIS_REPORTS = ("experiments/atom_shift.json", "experiments/review_budget.json")
# Files hashed by the release manifest, as globs relative to the repository root.
COVERED_GLOBS = (
    f"{EVIDENCE_DIR}/*.npz",
    f"{EVIDENCE_DIR}/*.json",
    "experiments/fmts_review.json",
    "experiments/requirements-fmts-review.txt",
    *ANALYSIS_REPORTS,
)


class ReleaseError(Exception):
    """Raised for malformed input that prevents verification."""


def is_text(path: str | Path) -> bool:
    return Path(path).suffix.lower() in TEXT_SUFFIXES


def lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_digest(path: Path) -> str:
    """SHA-256 of the file; text files are first normalised to LF."""
    data = path.read_bytes()
    return digest(lf(data) if is_text(path) else data)


def accepted_digests(path: Path) -> set[str]:
    """Digests a manifest may record for ``path`` (LF or CRLF form for text)."""
    data = path.read_bytes()
    if not is_text(path):
        return {digest(data)}
    text = lf(data)
    return {digest(text), digest(text.replace(b"\n", b"\r\n"))}


def resolve(root: Path, rel: str) -> Path:
    pure = PurePosixPath(rel)
    if not rel or pure.is_absolute() or ".." in pure.parts or "\\" in rel:
        raise ReleaseError(f"unsafe path in manifest: {rel!r}")
    return root.joinpath(*pure.parts)


def covered_files(root: Path) -> list[str]:
    found: set[str] = set()
    for pattern in COVERED_GLOBS:
        found.update(p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file())
    return sorted(found)


def build_manifest(root: Path) -> dict:
    files = {rel: {"sha256": canonical_digest(root / rel)} for rel in covered_files(root)}
    if not any(rel.endswith(".npz") for rel in files):
        raise ReleaseError("no prediction arrays found to cover")
    return {
        "schema": SCHEMA,
        "hash_policy": (
            "sha256; text files (" + " ".join(sorted(TEXT_SUFFIXES)) + ") are hashed after "
            "CRLF to LF normalisation, all other files byte for byte"
        ),
        "files": files,
    }


def write_manifest(root: Path) -> Path:
    path = root / MANIFEST
    text = json.dumps(build_manifest(root), indent=2, sort_keys=True) + "\n"
    path.write_bytes(text.encode("utf-8"))
    return path


def load_json(path: Path, errors: list[str]):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        errors.append(f"missing: {path.name}")
    except (ValueError, UnicodeDecodeError) as exc:
        errors.append(f"unreadable json {path.name}: {exc}")
    return None


def check_release_manifest(root: Path, errors: list[str], warnings: list[str]) -> int:
    manifest = load_json(root / MANIFEST, errors)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or not files or manifest.get("schema") != SCHEMA:
        errors.append(f"{MANIFEST}: wrong schema or no files listed")
        return 0
    for rel, entry in sorted(files.items()):
        try:
            path = resolve(root, rel)
        except ReleaseError as exc:
            errors.append(str(exc))
            continue
        expected = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(expected, str) or len(expected) != 64:
            errors.append(f"{rel}: no valid sha256 in manifest")
        elif not path.is_file():
            errors.append(f"missing: {rel}")
        elif canonical_digest(path) != expected:
            errors.append(f"altered: {rel}")
    if not any(rel.endswith(".npz") for rel in files):
        errors.append(f"{MANIFEST}: lists no prediction arrays")
    for rel in sorted(set(covered_files(root)).union(ANALYSIS_REPORTS)):
        if rel not in files:
            warnings.append(f"not covered by release manifest: {rel}")
    return len(files)


def paper_inputs(root: Path) -> tuple[set[str], set[str]]:
    """Files the paper sources read: (\\input files, figures), relative to the root."""
    inputs, figures = set(), set()
    for source in PAPER_SOURCES:
        if not (root / source).is_file():
            continue
        text = (root / source).read_text(encoding="utf-8")
        for name in re.findall(r"\\input\{([^}]+)\}", text):
            inputs.add("paper/" + (name if name.endswith(".tex") else name + ".tex"))
        for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            path = (root / "paper" / name).resolve()
            figures.add(path.relative_to(root.resolve()).as_posix())
    return inputs, figures


def match(root: Path, rel: str, recorded, source: str, errors: list[str]) -> bool:
    path = root / rel
    if not isinstance(recorded, str):
        errors.append(f"{source}: no sha256 recorded for {rel}")
    elif not path.is_file():
        errors.append(f"missing: {rel} (listed by {source})")
    elif recorded not in accepted_digests(path):
        errors.append(f"altered: {rel} (does not match {source})")
    else:
        return True
    return False


def check_internal_manifests(root: Path, errors: list[str]) -> int:
    checked = 0
    out = root / EVIDENCE_DIR

    hashes = load_json(out / "artifact_hashes.json", errors)
    if isinstance(hashes, dict):
        reports = {p.name for p in out.glob("*.json") if p.name != "artifact_hashes.json"}
        if set(hashes) != reports:
            errors.append(
                f"artifact_hashes.json lists a different set: {sorted(set(hashes) ^ reports)}"
            )
        for name, recorded in hashes.items():
            checked += match(
                root, f"{EVIDENCE_DIR}/{name}", recorded, "artifact_hashes.json", errors
            )

    table = load_json(out / "table_manifest.json", errors)
    if isinstance(table, dict):
        for key, rel in (
            ("source_sha256", f"{EVIDENCE_DIR}/esa_seed42.json"),
            ("table_sha256", "paper/fmts_review_table.tex"),
            ("figure_sha256", "docs/figures/fmts-remedy-decomposition.png"),
        ):
            checked += match(root, rel, table.get(key), "table_manifest.json", errors)

    build = load_json(root / "paper/build_manifest.json", errors)
    if isinstance(build, dict):
        if build.get("exit_status") != 0:
            errors.append("paper/build_manifest.json: build did not exit 0")
        if any((build.get("layout_and_reference_warnings") or {}).values()):
            errors.append("paper/build_manifest.json: layout or reference warnings recorded")
        artifacts = build.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            errors.append("paper/build_manifest.json: no artifacts listed")
        else:
            for name, entry in artifacts.items():
                recorded = entry.get("sha256") if isinstance(entry, dict) else None
                checked += match(root, f"paper/{name}", recorded, "build_manifest.json", errors)
            figures = build.get("figures")
            figures = figures if isinstance(figures, dict) else {}
            for rel, entry in figures.items():
                try:
                    resolve(root, rel)
                except ReleaseError as exc:
                    errors.append(str(exc))
                    continue
                recorded = entry.get("sha256") if isinstance(entry, dict) else None
                checked += match(root, rel, recorded, "build_manifest.json", errors)
            used_inputs, used_figures = paper_inputs(root)
            recorded_files = {f"paper/{name}" for name in artifacts} | set(figures)
            for rel in sorted((used_inputs | used_figures) - recorded_files):
                errors.append(f"paper/build_manifest.json: does not record {rel}")
    return checked


def verify(root: Path = ROOT) -> tuple[list[str], list[str], int]:
    errors: list[str] = []
    warnings: list[str] = []
    n = check_release_manifest(root, errors, warnings)
    n += check_internal_manifests(root, errors)
    return errors, warnings, n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root to verify")
    parser.add_argument(
        "--write-manifest", action="store_true", help="refresh the release manifest, then verify"
    )
    parser.add_argument("--strict", action="store_true", help="treat uncovered files as failures")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.write_manifest:
        print(f"wrote {write_manifest(root).relative_to(root).as_posix()}")
    errors, warnings, checked = verify(root)
    if args.strict:
        errors, warnings = errors + warnings, []
    for line in warnings:
        print(f"warning: {line}")
    for line in errors:
        print(f"FAIL: {line}", file=sys.stderr)
    if errors:
        print(f"release verification failed: {len(errors)} problem(s)", file=sys.stderr)
        return 1
    print(f"release verification passed: {checked} hashes matched, offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
