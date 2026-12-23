"""Round 4 provenance: package discovery, artifact hashes, comparison and child processes.

A round 4 package is ``scripts/r4_<name>.py``. Nothing here has to be edited to add one; the
convention is in ``docs/R4_REPRODUCTION.md``. Discovery parses the script and never imports it.

Package processes run under a guard (``GUARD_SOURCE``) that blocks the network and, for
offline runs, ``data/raw``, in the script and in the Python processes it starts.
"""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R4_DIR = "experiments/r4"
INDEX_PATH = f"{R4_DIR}/artifact_index.json"
ENVIRONMENT_PATH = f"{R4_DIR}/environment.json"
PROTOCOL = f"{R4_DIR}/protocol.json"
SPLITS = f"{R4_DIR}/splits.json"
RELEASE_MANIFEST = "experiments/release_manifest.json"
RAW_PROVENANCE = "ml/artifacts/fmts_review/input_provenance.json"
RAW_FILES = ("train_data.zip", "test_data.csv", "zenodo_4463683.zip")
# Files outside the round 4 folders that fix its splits and inputs.
PINNED_INPUTS = ("experiments/selector_config.json", RAW_PROVENANCE)
ARTIFACT_GLOBS = (f"{R4_DIR}/**/*", "ml/artifacts/r4/**/*", "ml/artifacts/r4_*/**/*")
NOT_INDEXED = (INDEX_PATH, ENVIRONMENT_PATH)
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".tex", ".tsv", ".txt", ".yaml", ".yml"}

# Scripts and modules that are the round 4 frame, not packages.
FRAME_SCRIPTS = {"prepare", "reproduce", "refit", "verify"}
FRAME_MODULES = {"data", "metrics", "protocol", "provenance"}
# Packages the round 4 plan expects; each group lists accepted names. Absent ones are pending.
EXPECTED_PACKAGES = (
    ("cascade",),
    ("history",),
    ("landmarks", "hazard", "horizons"),
    ("utility",),
    ("inference",),
)
DECLARATION_KEYS = {
    "after",
    "artifacts",
    "check_args",
    "check_needs_raw",
    "local_args",
    "smoke_args",
}

MAX_PROCESSES = 2
DEFAULT_ATOL = DEFAULT_RTOL = 1e-9
HIGH_RISK_THRESHOLD = -6.0
REVIEW_BUDGET = 0.05


class ProvenanceError(Exception):
    """Malformed input that prevents verification."""


class OfflineViolation(RuntimeError):
    """A guarded process reached for the network or the raw data."""


# Canonical serialisation and hashes.


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_safe(value):
    """Plain JSON types, with non-finite floats as the strings ``inf``, ``-inf`` and ``nan``."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def canonical_json_bytes(value) -> bytes:
    """Sorted keys, one-space indent, LF, final newline."""
    text = json.dumps(json_safe(value), indent=1, sort_keys=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProvenanceError(f"cannot read {Path(path).name}: {exc}") from exc


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_record(array) -> dict:
    """Dtype, shape and SHA-256 of the C-ordered bytes."""
    array = np.asarray(array)
    if array.dtype.hasobject:
        raise ProvenanceError("object arrays cannot be hashed; store plain dtypes")
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "sha256": sha256(array.tobytes(order="C")),
    }


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    try:
        if path.suffix.lower() == ".npy":
            return {"array": np.load(path, allow_pickle=False)}
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    except (OSError, ValueError, EOFError) as exc:
        raise ProvenanceError(f"cannot read {path.name}: {exc}") from exc


def file_record(path: Path) -> dict:
    """Array-level hashes for NumPy files (zip bytes differ by platform), else file bytes.

    Text files are hashed after CRLF to LF normalisation and ``.gz`` files after
    decompression.
    """
    suffix = path.suffix.lower()
    if suffix in (".npz", ".npy"):
        arrays = {name: array_record(a) for name, a in sorted(load_arrays(path).items())}
        return {"sha256": sha256(canonical_json_bytes(arrays)), "arrays": arrays}
    return {"sha256": sha256(content_bytes(path))}


def inner_suffix(path: Path) -> str:
    """The suffix that says what a file holds: ``.csv`` for ``x.csv.gz``."""
    suffix = path.suffix.lower()
    return Path(path.stem).suffix.lower() if suffix == ".gz" else suffix


def content_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix.lower() == ".gz":
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError) as exc:
            raise ProvenanceError(f"cannot read {path.name}: {exc}") from exc
    if inner_suffix(path) in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return data


def rng_stream(seed: int, *keys) -> np.random.Generator:
    """An independent PCG64 stream for each (seed, keys), stable across platforms."""
    if not keys:
        raise ValueError("name the stream")
    key = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    entropy = [int(seed), int.from_bytes(key[:16], "big")]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


# Package discovery.


@dataclass(frozen=True)
class Package:
    name: str
    script: str | None  # None: only the module exists, so there is nothing to run
    check_args: tuple[str, ...] | None = None
    local_args: tuple[str, ...] | None = None
    smoke_args: tuple[str, ...] | None = None
    after: tuple[str, ...] = ()
    artifact_globs: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    local_declared_none: bool = False
    check_needs_raw: bool = False


def _literal_loop_options(tree) -> set[str]:
    """Options added in a loop over literals: ``add_argument(flag)`` or ``(f"--{name}")``."""
    found = set()
    for loop in ast.walk(tree):
        if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)):
            continue
        try:
            values = ast.literal_eval(loop.iter)
        except ValueError:
            continue
        for node in ast.walk(loop):
            if not (
                isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
            ):
                continue
            for arg in node.args[:1]:
                if getattr(arg, "id", None) == loop.target.id:
                    found |= {str(value) for value in values}
                elif isinstance(arg, ast.JoinedStr) and len(arg.values) == 2:
                    head, tail = arg.values
                    if getattr(getattr(tail, "value", None), "id", None) == loop.target.id:
                        found |= {f"{head.value}{value}" for value in values}
    return found


def _parse_script(path: Path) -> tuple[set[str], dict]:
    """Option strings passed to ``add_argument`` and the literal ``R4_PACKAGE`` dict."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    options, declaration = _literal_loop_options(tree), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            options |= {a.value for a in node.args if isinstance(a, ast.Constant)}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", "") == "R4_PACKAGE" for target in node.targets
        ):
            declaration = ast.literal_eval(node.value)
    if not isinstance(declaration, dict):
        raise ValueError("R4_PACKAGE must be a dict")
    return options, declaration


def _read_package(name: str, path: Path, rel: str) -> Package:
    try:
        options, declaration = _parse_script(path)
        unknown = set(declaration) - DECLARATION_KEYS
        if unknown:
            raise ValueError(f"unknown R4_PACKAGE keys {sorted(unknown)}")
        args = {}
        for mode in ("check", "local", "smoke"):
            key = f"{mode}_args"
            if key in declaration:
                value = declaration[key]
                args[key] = None if value is None else tuple(str(v) for v in value)
            else:
                args[key] = (f"--{mode}",) if f"--{mode}" in options else None
        after = tuple(str(v) for v in declaration.get("after", ()))
        globs = tuple(str(v) for v in declaration.get("artifacts", ()))
    except (SyntaxError, ValueError, TypeError) as exc:
        return Package(name, rel, problems=(f"cannot be parsed: {exc}",))
    problems = []
    local_declared_none = "local_args" in declaration and args["local_args"] is None
    if args["check_args"] is None:
        problems.append("no --check")
    if args["local_args"] is None and not local_declared_none:
        problems.append("no --local (declare R4_PACKAGE['local_args'] = None if derived)")
    return Package(
        name,
        rel,
        after=after,
        artifact_globs=globs,
        problems=tuple(problems),
        local_declared_none=local_declared_none,
        check_needs_raw=bool(declaration.get("check_needs_raw", False)),
        **args,
    )


def _ordered(packages: dict[str, Package]) -> list[Package]:
    """Alphabetical, except that a package follows the ones named in ``after``."""
    done: list[str] = []
    waiting = sorted(packages)
    while waiting:
        ready = [
            name
            for name in waiting
            if all(dep in done or dep not in packages for dep in packages[name].after)
        ]
        if not ready:
            raise ProvenanceError(f"dependency cycle among packages: {waiting}")
        done.append(ready[0])
        waiting.remove(ready[0])
    return [packages[name] for name in done]


def _imported_r4_modules(root: Path) -> set[str]:
    """Names of ``r4_*`` modules that other code imports, so they are libraries."""
    names = set()
    for path in [*(root / "scripts").glob("r4_*.py"), *(root / "ml/src").glob("r4_*.py")]:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = [node.module or ""]
            else:
                continue
            for module in imported:
                if module.startswith("r4_") and module != path.stem:
                    names.add(module.removeprefix("r4_"))
    return names


def discover(root: Path = ROOT) -> list[Package]:
    packages = {}
    for path in sorted((root / "scripts").glob("r4_*.py")):
        name = path.stem.removeprefix("r4_")
        if name not in FRAME_SCRIPTS:
            packages[name] = _read_package(name, path, path.relative_to(root).as_posix())
    libraries = _imported_r4_modules(root) | FRAME_MODULES
    for path in sorted((root / "ml/src").glob("r4_*.py")):
        name = path.stem.removeprefix("r4_")
        if name not in libraries and name not in packages:
            packages[name] = Package(name, None)
    return _ordered(packages)


def pending_packages(packages: list[Package]) -> list[str]:
    runnable = {p.name for p in packages if p.script}
    return ["/".join(group) for group in EXPECTED_PACKAGES if not runnable & set(group)]


# Artifact index.


def artifact_files(root: Path = ROOT) -> list[str]:
    found = {rel for rel in PINNED_INPUTS if (root / rel).is_file()}
    for pattern in ARTIFACT_GLOBS:
        for path in root.glob(pattern):
            rel = path.relative_to(root).as_posix()
            parts = rel.split("/")
            if not path.is_file() or "__pycache__" in parts or path.suffix in (".tmp", ".pyc"):
                continue
            if rel not in NOT_INDEXED and not any(p.startswith(".") for p in parts):
                found.add(rel)
    return sorted(found)


def owner(rel: str, packages: list[Package], root: Path = ROOT) -> str:
    """The package an artifact belongs to, ``contract``, ``input`` or ``unclaimed``."""
    if rel in (PROTOCOL, SPLITS):
        return "contract"
    if rel in PINNED_INPUTS:
        return "input"
    for package in packages:
        if any(Path(root / rel).match(glob) for glob in package.artifact_globs):
            return package.name
    parts = rel.split("/")
    if rel.startswith(f"{R4_DIR}/"):
        head = parts[2]
    elif parts[2] == "r4":
        head = parts[3]
    else:
        head = parts[2].removeprefix("r4_")
    head = head.split(".")[0]
    for name in sorted((p.name for p in packages), key=len, reverse=True):
        if head == name or head.startswith((f"{name}_", f"{name}-")):
            return name
    return "unclaimed"


def artifact_kind(rel: str) -> str:
    name = rel.rsplit("/", 1)[-1].lower().removesuffix(".gz")
    for kind, pattern in (
        ("split", r"split|fold"),
        ("label", r"label"),
        ("config", r"config|selected|protocol"),
        ("predictions", r"pred|forecast"),
    ):
        if re.search(pattern, name):
            return kind
    if rel.startswith(f"{R4_DIR}/") and name.endswith(".json"):
        return "report"
    return "array" if name.endswith((".npz", ".npy")) else "other"


def build_index(root: Path = ROOT) -> dict:
    packages = discover(root)
    files = {}
    for rel in artifact_files(root):
        record = file_record(root / rel)
        record["kind"] = artifact_kind(rel)
        record["package"] = owner(rel, packages, root)
        files[rel] = record
    return {
        "schema": 1,
        "hash_policy": (
            "npz and npy: per-array SHA-256 of dtype, shape and bytes; gz: the decompressed "
            "content; text: SHA-256 after CRLF to LF; all other files byte for byte"
        ),
        "files": files,
    }


def diff_index(recorded: dict, current: dict) -> dict[str, list[str]]:
    old, new = recorded.get("files", {}), current.get("files", {})
    modified = []
    for rel in sorted(old.keys() & new.keys()):
        if old[rel]["sha256"] != new[rel]["sha256"]:
            before, after = old[rel].get("arrays", {}), new[rel].get("arrays", {})
            changed = sorted(
                n for n in before.keys() | after.keys() if before.get(n) != after.get(n)
            )
            modified.append(f"{rel} (arrays: {', '.join(changed)})" if changed else rel)
    return {
        "modified": modified,
        "missing": sorted(old.keys() - new.keys()),
        "unindexed": sorted(new.keys() - old.keys()),
    }


def git_ignored(root: Path, paths: list[str]) -> list[str]:
    """Indexed files that a fresh clone would not have. Empty when git is unavailable."""
    try:
        done = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            cwd=root,
            input="\n".join(paths),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    return done.stdout.split() if done.returncode == 0 else []


def _ids_digest(ids) -> str:
    return sha256(json.dumps(sorted(int(i) for i in ids), separators=(",", ":")).encode())


def split_errors(root: Path = ROOT) -> list[str]:
    """Offline consistency of the split manifest with the protocol and the raw-file record."""
    missing = [rel for rel in (PROTOCOL, SPLITS, RAW_PROVENANCE) if not (root / rel).is_file()]
    if missing:
        return [f"missing: {rel}" for rel in missing]
    errors = []
    try:
        protocol, splits = read_json(root / PROTOCOL), read_json(root / SPLITS)
        digest = sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode())
        if splits["protocol_sha256"] != digest:
            errors.append("splits.json was not built from this protocol.json")
        if splits["raw_sha256"] != read_json(root / RAW_PROVENANCE):
            errors.append("splits.json raw hashes differ from the recorded raw inputs")
        folds = splits["outer_folds"]
        ids = [i for fold in folds for i in fold["test_ids"]]
        if len(set(ids)) != len(ids) or len(ids) != splits["events"]:
            errors.append("outer test sets are not a partition of the events")
        if _ids_digest(ids) != splits["event_ids_sha256"]:
            errors.append("outer test IDs differ from event_ids_sha256")
        for fold in folds:
            test = set(fold["test_ids"])
            if (
                _ids_digest(test) != fold["test_ids_sha256"]
                or _ids_digest(set(ids) - test) != fold["train_ids_sha256"]
                or len(fold["inner_fold_by_sorted_train_id"]) != fold["train_events"]
            ):
                errors.append(f"outer fold {fold['fold']} does not match its digests")
    except (ProvenanceError, KeyError, TypeError) as exc:
        errors.append(f"split manifest unreadable: {exc!r}")
    return errors


def verify(root: Path = ROOT, strict: bool = False) -> tuple[list[str], list[str]]:
    """(errors, warnings). Modified or missing entries always fail; ``strict`` fails more."""
    errors, warnings = split_errors(root), []
    try:
        current = build_index(root)
    except ProvenanceError as exc:
        return errors + [str(exc)], warnings
    path = root / INDEX_PATH
    if not path.is_file():
        (errors if strict else warnings).append(f"no {INDEX_PATH}; run r4_verify.py --write-index")
        return errors, warnings
    diff = diff_index(read_json(path), current)
    errors += [f"modified: {item}" for item in diff["modified"]]
    errors += [f"missing: {item}" for item in diff["missing"]]
    (errors if strict else warnings).extend(f"not indexed: {item}" for item in diff["unindexed"])
    ignored = git_ignored(root, list(current["files"]))
    (errors if strict else warnings).extend(f"ignored by git: {item}" for item in ignored)
    return errors, warnings


def write_index(root: Path = ROOT, accept_changes: bool = False) -> dict[str, list[str]]:
    """Record the current artifacts. Changing or dropping an entry needs ``accept_changes``."""
    problems = split_errors(root)
    if problems:
        raise ProvenanceError("; ".join(problems))
    current = build_index(root)
    path = root / INDEX_PATH
    recorded = read_json(path) if path.is_file() else {"files": {}}
    diff = diff_index(recorded, current)
    if (diff["modified"] or diff["missing"]) and not accept_changes:
        changed = ", ".join(diff["modified"] + diff["missing"])
        raise ProvenanceError(f"recorded artifacts changed ({changed}); use --accept-changes")
    path.write_bytes(canonical_json_bytes(current))
    return diff


def historical_digests(root: Path = ROOT) -> dict[str, str | None]:
    """The released evidence and its manifest, to show that a run left them alone."""
    path = root / RELEASE_MANIFEST
    if not path.is_file():
        return {}
    result = {}
    for rel in [RELEASE_MANIFEST, *read_json(path)["files"]]:
        file = root / rel
        if file.is_file():
            data = file.read_bytes()
            if file.suffix.lower() in TEXT_SUFFIXES | {".bib", ".toml"}:
                data = data.replace(b"\r\n", b"\n")
            result[rel] = sha256(data)
        else:
            result[rel] = None
    return result


def changed_keys(before: dict, after: dict) -> list[str]:
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


# Platform comparison: exact equality, numerical tolerance and decisions are reported apart.

FORECAST_NAME = re.compile(r"forecast|pred|challenge|raw|risk|hurdle", re.I)
RANKING_NAME = re.compile(r"ranking|score", re.I)
FOLD_NAMES = ("outer_fold", "fold")
# Columns that together name one review block in a long prediction table.
BLOCK_NAMES = ("procedure", "partition", "population", "horizon", "outer_fold")
# Run metadata: it differs between machines without any result differing.
METADATA_KEY = re.compile(
    r"seconds|runtime|elapsed|platform|python|versions?\b|environment|array_sha256", re.I
)
METADATA_FILE = re.compile(r"^(runtime|timing|environment)[^/]*\.json$")
NOT_COMPARED = (".png", ".pdf", ".svg")  # renderings: their bytes depend on the platform


def review_weights(score: np.ndarray, fold: np.ndarray | None) -> np.ndarray:
    """Probability that each event is reviewed at the 5% budget, ties shared, per block."""
    fold = np.zeros(score.size) if fold is None else fold
    weights = np.zeros(score.size)
    for value in np.unique(fold):
        index = np.flatnonzero(fold == value)
        block = score[index]
        count = math.ceil(REVIEW_BUDGET * index.size - 1e-9)
        cut = np.sort(block)[::-1][count - 1]
        above, tied = block > cut, block == cut
        weights[index] = above + tied * ((count - above.sum()) / tied.sum())
    return weights


def compare_array(
    name: str,
    left: np.ndarray,
    right: np.ndarray,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    fold: np.ndarray | None = None,
) -> dict:
    """One changed call or review selection is a decision difference, whatever its size."""
    left, right = np.asarray(left), np.asarray(right)
    exact = (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )
    result = {"exact": exact, "within_tolerance": exact, "decision_equal": exact}
    result |= {"changed_calls": 0, "changed_reviews": 0}
    if exact:
        return result
    if left.shape != right.shape:
        return result | {"note": f"shape {left.shape} against {right.shape}"}
    if left.dtype.kind != "f" or right.dtype.kind != "f":
        same = left.dtype.kind == right.dtype.kind and bool(np.array_equal(left, right))
        return result | {"within_tolerance": same, "decision_equal": same}
    close = np.isclose(left, right, rtol=rtol, atol=atol, equal_nan=True)
    finite = np.isfinite(left) & np.isfinite(right)
    result["within_tolerance"] = bool(close.all())
    result["max_abs_difference"] = float(np.abs(left - right)[finite].max(initial=0.0))
    if FORECAST_NAME.search(name):
        calls = (left >= HIGH_RISK_THRESHOLD) != (right >= HIGH_RISK_THRESHOLD)
        result["changed_calls"] = int((calls | (np.isnan(left) != np.isnan(right))).sum())
    if RANKING_NAME.search(name) and left.ndim == 1 and left.size:
        difference = review_weights(left, fold) - review_weights(right, fold)
        result["changed_reviews"] = int((np.abs(difference) > 1e-12).sum())
    result["decision_equal"] = not (result["changed_calls"] or result["changed_reviews"])
    return result


def _table(path: Path) -> dict[str, np.ndarray]:
    text = content_bytes(path).decode("utf-8")
    delimiter = "\t" if inner_suffix(path) == ".tsv" else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    header, body = rows[0] if rows else [], rows[1:]
    columns = {}
    for i, name in enumerate(header):
        values = [row[i] if i < len(row) else "" for row in body]
        try:
            if FORECAST_NAME.search(name) or RANKING_NAME.search(name):
                raise ValueError("a forecast or score column is numeric, never discrete")
            columns[name] = np.array([int(v) for v in values], dtype=np.int64)
        except ValueError:
            try:
                columns[name] = np.array([float(v) for v in values])
            except ValueError:
                columns[name] = np.array(values, dtype=str)
    return columns


def _blocks(arrays: dict[str, np.ndarray]) -> np.ndarray | None:
    """One review block label per row, from the columns or the fold array."""
    names = [n for n in BLOCK_NAMES if n in arrays and arrays[n].ndim == 1]
    if "outer_fold" not in names:
        return next((arrays[n] for n in FOLD_NAMES if n in arrays), None)
    if len({arrays[n].size for n in names}) != 1:
        return None
    rows = zip(*(arrays[n].tolist() for n in names), strict=True)
    return np.array(["|".join(map(str, row)) for row in rows])


def _named_arrays(path: Path) -> dict[str, np.ndarray]:
    if path.suffix.lower() in (".npz", ".npy"):
        return load_arrays(path)
    return _table(path)


def _json_leaves(value, path="$"):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _json_leaves(value[key], f"{path}.{key}")
    elif isinstance(value, list):
        yield f"{path}.length", len(value)
        for i, item in enumerate(value):
            yield from _json_leaves(item, f"{path}[{i}]")
    else:
        yield path, value


def _compare_json(left, right, atol, rtol) -> dict[str, dict]:
    a, b = dict(_json_leaves(left)), dict(_json_leaves(right))
    missing = object()
    parts = {}
    for key in sorted(a.keys() | b.keys()):
        x, y = a.get(key, missing), b.get(key, missing)
        if type(x) is float and type(y) is float:
            field = re.sub(r"\[\d+\]", "", key).rsplit(".", 1)[-1]
            part = compare_array(field, np.array([x]), np.array([y]), atol, rtol)
            part["changed_reviews"] = 0
            part["decision_equal"] = not part["changed_calls"]
        else:
            same = type(x) is type(y) and x == y
            part = {"exact": same, "within_tolerance": same, "decision_equal": same}
        if not part["exact"] and METADATA_KEY.search(key):
            part |= {"within_tolerance": True, "decision_equal": True, "changed_calls": 0}
        if not part["exact"]:
            parts[key] = part
    return parts


def replay_difference(
    saved: bytes, rebuilt: bytes, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
) -> tuple[bool, str]:
    """Whether a rebuilt JSON report agrees with the saved one, and how closely.

    Equal bytes, after CRLF to LF, pass at once. Otherwise every key, length and non-float
    value must be equal and every float within tolerance: other machines can differ in the
    last bits of a sum or a transcendental function.
    """
    saved = saved.replace(b"\r\n", b"\n")
    if saved == rebuilt:
        return True, "byte-identical"
    a, b = dict(_json_leaves(json.loads(saved))), dict(_json_leaves(json.loads(rebuilt)))
    floats, largest, failures = 0, 0.0, []
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
            failures.append(f"{key}: present on one side only")
            continue
        x, y = a[key], b[key]
        if type(x) is type(y) and x == y:
            continue
        if type(x) is float and type(y) is float:
            floats += 1
            largest = max(largest, abs(x - y))
            if np.isclose(x, y, rtol=rtol, atol=atol):
                continue
        failures.append(f"{key}: saved {x!r}, rebuilt {y!r}")
    summary = (
        f"not byte-identical: {floats} of {len(a)} values differ as floats, "
        f"largest absolute difference {largest:.3g}"
    )
    if failures:
        shown = "".join(f"\n  {line}" for line in failures[:10])
        return False, f"{summary}; {len(failures)} beyond tolerance or unequal:{shown}"
    return True, f"{summary}; all within atol={atol:g}, rtol={rtol:g}, everything else equal"


def _combine(parts) -> dict:
    parts = list(parts)
    return {
        "exact": all(p["exact"] for p in parts),
        "within_tolerance": all(p["within_tolerance"] for p in parts),
        "decision_equal": all(p["decision_equal"] for p in parts),
        "changed_calls": sum(p.get("changed_calls", 0) for p in parts),
        "changed_reviews": sum(p.get("changed_reviews", 0) for p in parts),
    }


def compare_file(left: Path, right: Path, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL) -> dict:
    """Verdict for one artifact, with the differing arrays or fields under ``differences``."""
    suffix = inner_suffix(left)
    if file_record(left)["sha256"] == file_record(right)["sha256"]:
        return _combine([]) | {"differences": {}}
    different = {"exact": False, "within_tolerance": False, "decision_equal": False}
    if suffix in (".npz", ".npy", ".csv", ".tsv"):
        a, b = _named_arrays(left), _named_arrays(right)
        blocks = _blocks(a)
        parts = {}
        for name in sorted(a.keys() | b.keys()):
            if name not in a or name not in b:
                parts[name] = different | {"note": "present on one side only"}
                continue
            fold = blocks if blocks is not None and blocks.shape == a[name].shape else None
            part = compare_array(name, a[name], b[name], atol, rtol, fold)
            if not part["exact"]:
                parts[name] = part
    elif suffix == ".json":
        parts = _compare_json(read_json(left), read_json(right), atol, rtol)
    else:
        parts = {"bytes": different}
    return _combine(parts.values()) | {"differences": parts}


def _comparable(root: Path) -> set[str]:
    return {
        rel
        for rel in artifact_files(root)
        if rel not in PINNED_INPUTS
        and not rel.endswith(NOT_COMPARED)
        and not METADATA_FILE.match(rel.rsplit("/", 1)[-1])
    }


def compare_trees(left: Path, right: Path, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL) -> dict:
    """Compare the round 4 artifacts of two trees that share the repository layout.

    Figures and run-time records are left out; verification still hashes them.
    """
    a, b = _comparable(left), _comparable(right)
    files = {}
    for rel in sorted(a | b):
        if rel in a and rel in b:
            verdict = compare_file(left / rel, right / rel, atol, rtol)
        else:
            verdict = {"exact": False, "within_tolerance": False, "decision_equal": False}
            verdict["note"] = f"only on the {'left' if rel in a else 'right'}"
        if not verdict["exact"]:
            files[rel] = verdict
    return _combine(files.values()) | {
        "compared": len(a | b),
        "atol": atol,
        "rtol": rtol,
        "files": files,
    }


def summarize_comparison(result: dict) -> list[str]:
    lines = [
        f"compared {result['compared']} files: exact={result['exact']} "
        f"within_tolerance={result['within_tolerance']} "
        f"decision_equal={result['decision_equal']} changed_calls={result['changed_calls']} "
        f"changed_reviews={result['changed_reviews']}"
    ]
    for rel, verdict in result["files"].items():
        flags = [k for k in ("within_tolerance", "decision_equal") if not verdict[k]]
        note = verdict.get("note") or (f"fails {', '.join(flags)}" if flags else "not exact only")
        lines.append(f"  {rel}: {note}")
    return lines


# Child processes and the environment record.


# The guard is a sitecustomize module, so worker processes of a package load it too. It uses
# the standard library only: it must not import NumPy before a package sets its thread counts.
GUARD_SOURCE = r"""
import atexit
import os
import sys

_ROOT = os.environ.get("R4_GUARD_ROOT")
_STATE = os.environ.get("R4_GUARD_STATE")


def _record(name, line):
    with open(os.path.join(_STATE, name), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _peak_mb():
    if os.name != "nt":
        import resource

        peak = max(
            resource.getrusage(who).ru_maxrss
            for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        )
        return peak / (1024**2 if sys.platform == "darwin" else 1024)
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)]
        _fields_ += [(f"c{i}", ctypes.c_size_t) for i in range(8)]  # c0 is the peak

    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters.c0 / 1024**2


def _at_exit():
    peak = _peak_mb()
    if peak is not None:
        _record("peaks", f"{peak:.1f}")


def _install():
    raw = os.path.normcase(os.path.abspath(os.path.join(_ROOT, "data", "raw"))) + os.sep
    allow_raw = os.environ.get("R4_GUARD_ALLOW_RAW") == "1"
    local = {"127.0.0.1", "::1", "localhost"}

    def hook(event, args):
        problem = None
        if event == "open" and not allow_raw and isinstance(args[0], (str, bytes)):
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if path.startswith(raw):
                problem = "raw: " + os.path.basename(path)
        elif event == "urllib.Request":
            problem = "network: request to " + str(args[0]).split("?")[0]
        elif event in ("socket.connect", "socket.sendto"):
            # A string address is a local Unix socket, used by multiprocessing.
            if isinstance(args[1], tuple) and args[1][0] not in local:
                problem = "network: " + event
        elif event in ("socket.getaddrinfo", "socket.gethostbyname"):
            if args[0] is not None and args[0] not in local:
                problem = "network: " + event
        if problem:
            _record("violations", problem)
            raise RuntimeError("r4 guard: " + problem)

    atexit.register(_at_exit)
    sys.addaudithook(hook)


if _ROOT and _STATE:
    _install()
"""


def child_env(root: Path) -> dict[str, str]:
    """One numerical thread, fixed hash seed, at most two processes per package."""
    env = dict(os.environ)
    for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB_MAXIMUM"):
        env[f"{name}_NUM_THREADS"] = "1"
    env |= {
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "R4_MAX_PROCESSES": str(MAX_PROCESSES),
    }
    paths = [str(root / "ml/src"), str(ROOT / "ml/src"), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
    return env


def run_guarded(
    script: Path,
    args: tuple[str, ...],
    root: Path = ROOT,
    allow_raw: bool = False,
    timeout: float | None = None,
) -> dict:
    """Run a script under the guard; return status, output, time, memory and violations."""
    with tempfile.TemporaryDirectory(prefix="r4-run-", ignore_cleanup_errors=True) as directory:
        state = Path(directory)
        (state / "sitecustomize.py").write_text(GUARD_SOURCE, encoding="utf-8")
        env = child_env(root)
        env["PYTHONPATH"] = os.pathsep.join([str(state), env["PYTHONPATH"]])
        env |= {
            "R4_GUARD_ROOT": str(root),
            "R4_GUARD_STATE": str(state),
            "R4_GUARD_ALLOW_RAW": "1" if allow_raw else "0",
        }
        start = time.perf_counter()
        with (state / "output").open("w+b") as output:
            try:
                status = subprocess.run(
                    [sys.executable, "-B", str(script), *args],
                    cwd=root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
            wall = time.perf_counter() - start
            output.seek(0)
            text = output.read().decode("utf-8", errors="replace")

        def lines(name):
            path = state / name
            return path.read_text(encoding="utf-8").split("\n")[:-1] if path.is_file() else []

        violations = sorted(set(lines("violations")))
        peaks = [float(v) for v in lines("peaks")]
    if violations and status == 0:  # a script that swallows the error still fails
        status = 3
    return {
        "returncode": status,
        "output": text.replace("\r\n", "\n"),
        "wall_seconds": round(wall, 3),
        "peak_memory_mb": max(peaks, default=None),
        "violations": violations,
    }


def _total_memory_mb() -> int | None:
    if os.name != "nt":
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1024**2
        except (ValueError, OSError):
            return None
    import ctypes

    kilobytes = ctypes.c_ulonglong()
    if not ctypes.WinDLL("kernel32").GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes)):
        return None
    return kilobytes.value // 1024


def _cpu_model() -> str:
    try:
        if os.name == "nt":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment_record(root: Path = ROOT) -> dict:
    """Packages, CPU and disk use. No host name, user name or absolute path."""
    versions, mismatches = {}, {}
    requirements = root / "experiments/release-requirements.txt"
    if requirements.is_file():
        for line in requirements.read_text(encoding="utf-8").splitlines():
            if "==" not in line or line.startswith("#"):
                continue
            name, pinned = (part.strip() for part in line.split("==", 1))
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
            if versions[name] != pinned:
                mismatches[name] = {"pinned": pinned, "installed": versions[name]}
    sizes = [(root / rel).stat().st_size for rel in artifact_files(root)]
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "total_memory_mb": _total_memory_mb(),
        "packages": versions,
        "differs_from_pins": mismatches,
        "threads_per_process": 1,
        "max_processes": MAX_PROCESSES,
        "disk": {
            "r4_artifact_files": len(sizes),
            "r4_artifact_bytes": sum(sizes),
            "free_bytes": shutil.disk_usage(root).free,
        },
    }


def update_environment(path: Path, section: str, record: dict) -> None:
    """Replace one run section, keeping those of the other modes."""
    current = read_json(path) if path.is_file() else {}
    sections = current.get("sections", {})
    sections[section] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes({"schema": 1, "sections": sections}))
