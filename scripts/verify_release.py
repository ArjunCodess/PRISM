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
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "experiments/release_manifest.json"
EVIDENCE_DIR = "ml/artifacts/fmts_review"
SELECTOR_DIR = "ml/artifacts/selector"
SELECTOR_CONFIG = "experiments/selector_config.json"
WINDOWS_REFIT = "experiments/refit_windows.json"
LINUX_REFIT = "experiments/refit_linux.json"
FLOOR_AUDIT = "experiments/floor_audit.json"
SCHEMA = 1
TEXT_SUFFIXES = {".json", ".tex", ".bib", ".py", ".md", ".txt", ".yml", ".yaml", ".toml"}
PAPER_SOURCES = ("paper/main.tex", "paper/supplement.tex")
PAPER_PDFS = tuple(source.removesuffix(".tex") + ".pdf" for source in PAPER_SOURCES)
ANALYSIS_REPORTS = (
    "experiments/atom_shift.json",
    "experiments/review_budget.json",
    FLOOR_AUDIT,
    "experiments/selector.json",
)
REQUIRED_EVIDENCE = (
    "experiments/fmts_review.json",
    "experiments/requirements-fmts-review.txt",
    "experiments/release-requirements.txt",
    SELECTOR_CONFIG,
    WINDOWS_REFIT,
    *ANALYSIS_REPORTS,
)
REFIT_SOURCES = {
    "config_sha256": "experiments/fmts_review.json",
    "source_sha256": "ml/src/fmts_review.py",
    "remedies_sha256": "ml/src/fmts_remedies.py",
}
# Files hashed by the release manifest, as globs relative to the repository root.
COVERED_GLOBS = (
    f"{EVIDENCE_DIR}/*.npz",
    f"{EVIDENCE_DIR}/*.json",
    f"{SELECTOR_DIR}/*.npz",
    LINUX_REFIT,
    *REQUIRED_EVIDENCE,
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
    missing = set(REQUIRED_EVIDENCE) - files.keys()
    if missing:
        raise ReleaseError(f"missing release evidence: {', '.join(sorted(missing))}")
    missing = selector_archives(root) - files.keys()
    if missing:
        raise ReleaseError(f"missing selector archives: {', '.join(sorted(missing))}")
    if not any(rel.startswith(f"{EVIDENCE_DIR}/") and rel.endswith(".npz") for rel in files):
        raise ReleaseError("no FMTS prediction arrays found to cover")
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


def selector_archives(root: Path) -> set[str]:
    """List the saved inputs required by the selector report protocol."""
    cfg = json.loads((root / SELECTOR_CONFIG).read_bytes())
    blocks = [f"id_rotation{i}" for i in range(cfg["id_blocks"]["rotations"])]
    blocks += [f"flux_{direction}" for direction in cfg["flux_blocks"]["directions"]]
    names = ["events", *(f"redraw_seed{seed}" for seed in cfg["redraw_seeds"])]
    names += [run for name in blocks for run in (name, f"{name}_implied")]
    return {f"{SELECTOR_DIR}/{name}.npz" for name in names}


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
    if not any(rel.startswith(f"{EVIDENCE_DIR}/") and rel.endswith(".npz") for rel in files):
        errors.append(f"{MANIFEST}: lists no FMTS prediction arrays")
    required = set(REQUIRED_EVIDENCE)
    try:
        required.update(selector_archives(root))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"{SELECTOR_CONFIG}: cannot determine required archives: {exc}")
    if (root / LINUX_REFIT).exists():
        required.add(LINUX_REFIT)
    for rel in sorted(required - files.keys()):
        errors.append(f"required evidence is absent from release manifest: {rel}")
    for rel in sorted(set(covered_files(root)) - required - files.keys()):
        warnings.append(f"not covered by release manifest: {rel}")
    return len(files)


def paper_inputs(root: Path) -> tuple[set[str], set[str]]:
    """Find TeX inputs transitively, using the paper directory as the TeX working directory."""
    pending = list(PAPER_SOURCES)
    visited = set(PAPER_SOURCES)
    inputs, figures = set(), set()
    while pending:
        source = pending.pop()
        if not (root / source).is_file():
            continue
        text = (root / source).read_text(encoding="utf-8")
        text = re.sub(r"(?<!\\)%[^\n]*", "", text)
        for name in re.findall(r"\\input\{([^}]+)\}", text):
            path = (root / "paper" / name).with_suffix(Path(name).suffix or ".tex").resolve()
            rel = path.relative_to(root.resolve()).as_posix()
            inputs.add(rel)
            if rel not in visited:
                visited.add(rel)
                pending.append(rel)
        for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            path = (root / "paper" / name).resolve()
            figures.add(path.relative_to(root.resolve()).as_posix())
    return inputs, figures


def match(root: Path, rel: str, recorded, source: str, errors: list[str]) -> bool:
    try:
        path = resolve(root, rel)
    except ReleaseError as exc:
        errors.append(str(exc))
        return False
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
            try:
                used_inputs, used_figures = paper_inputs(root)
            except (ValueError, OSError) as exc:
                errors.append(f"paper inputs: {exc}")
                return checked
            recorded_files = {f"paper/{name}" for name in artifacts} | set(figures)
            required = used_inputs | used_figures | set(PAPER_SOURCES) | set(PAPER_PDFS)
            for rel in sorted(required - recorded_files):
                errors.append(f"paper/build_manifest.json: does not record {rel}")
    return checked


def check_refit_report(root: Path, rel: str, errors: list[str]) -> None:
    report = load_json(root / rel, errors)
    if not isinstance(report, dict) or "failure" in report or report.get("errors") != []:
        errors.append(f"{rel}: does not record a successful refit comparison")
        return

    platform = "Windows" if rel == WINDOWS_REFIT else "Linux"
    if not str(report.get("platform", "")).startswith(f"{platform}-"):
        errors.append(f"{rel}: expected a {platform} comparison")

    reference = {p.name for p in (root / EVIDENCE_DIR).glob("*_predictions.npz")}
    archives = report.get("archives")
    if (
        not isinstance(archives, dict)
        or set(archives) != reference
        or report.get("expected_archives") != len(reference)
        or report.get("compared_archives") != len(reference)
    ):
        errors.append(f"{rel}: archive inventory differs from the shipped predictions")
        return

    levels: Counter[str] = Counter()
    arrays = 0
    for name, entry in archives.items():
        if (
            not isinstance(entry, dict)
            or entry.get("errors") != []
            or entry.get("level") not in ("byte-identical", "arrays equal", "different")
            or type(entry.get("array_count")) is not int
            or entry["array_count"] <= 0
        ):
            errors.append(f"{rel}: invalid archive comparison for {name}")
            continue
        levels[entry["level"]] += 1
        arrays += entry["array_count"]
    if report.get("levels") != dict(levels) or report.get("compared_arrays") != arrays:
        errors.append(f"{rel}: comparison totals disagree with the archive entries")
    if report.get("require_identical") and levels["byte-identical"] != len(reference):
        errors.append(f"{rel}: byte-identical comparison was required")

    provenance = load_json(root / EVIDENCE_DIR / "input_provenance.json", errors)
    if provenance is None or report.get("input_sha256") != provenance:
        errors.append(f"{rel}: input hashes disagree with the recorded provenance")
    config = load_json(root / REFIT_SOURCES["config_sha256"], errors)
    if isinstance(config, dict):
        for key, setting in (
            ("seeds", "redraw_seeds"),
            ("paired_bootstrap_draws", "bootstrap"),
            ("high_threshold", "high_threshold"),
        ):
            if setting not in config or report.get(key) != config[setting]:
                errors.append(f"{rel}: {key} disagrees with the frozen FMTS configuration")
    fit_hashes = report.get("fit_source_hashes_lf")
    if not isinstance(fit_hashes, dict):
        errors.append(f"{rel}: missing normalized fit source hashes")
        return
    for key, source in REFIT_SOURCES.items():
        path = root / source
        if not path.is_file() or fit_hashes.get(key) != canonical_digest(path):
            errors.append(f"{rel}: normalized fit source hash disagrees with {source}")


def verify(root: Path = ROOT) -> tuple[list[str], list[str], int]:
    errors: list[str] = []
    warnings: list[str] = []
    n = check_release_manifest(root, errors, warnings)
    n += check_internal_manifests(root, errors)
    check_refit_report(root, WINDOWS_REFIT, errors)
    if (root / LINUX_REFIT).exists():
        check_refit_report(root, LINUX_REFIT, errors)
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
        try:
            print(f"wrote {write_manifest(root).relative_to(root).as_posix()}")
        except (ReleaseError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"FAIL: cannot write release manifest: {exc}", file=sys.stderr)
            return 1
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
    if not (root / LINUX_REFIT).is_file():
        print(f"Linux refit evidence unavailable: {LINUX_REFIT} is absent")
    print(f"release verification passed: {checked} hashes matched, offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
