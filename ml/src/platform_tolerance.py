"""Tolerance-based comparison of FMTS prediction archives across platforms.

Byte identity (``refit_compare.py --require-identical``) is the release standard on one
machine. Across operating systems the frozen XGBoost fit is not byte-reproducible (see
``docs/PLATFORM_DETERMINISM.md``), so this module grades a refit instead of only
accepting or rejecting it:

* float arrays pass when every element satisfies ``|a - b| <= atol + rtol * |b|``
  (``numpy.isclose`` semantics, NaN equal to NaN);
* discrete arrays (bool, int, ids) must match exactly;
* a changed policy selection passes only when it was a near tie: the lexicographic
  selection keys of the two choices differ by less than ``min_margin`` (relative, on the
  first differing component) in the reference run, and in the refit run when its report
  is available. A changed selection whose margin is unknown fails.

The tolerances are a statement of what is accepted, not evidence that a platform
difference is small. A refit can fail this mode, as the recorded Linux refit does.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DEFAULT_ATOL = 1e-6
DEFAULT_RTOL = 1e-6
DEFAULT_MIN_SELECTION_MARGIN = 0.01
FLOAT_NOISE = 1e-6
SMALL_DIFFERENCE = 1e-3
EXACT_ARRAYS = ("event_id", "y")
SELECTION_FIELDS = ("esa_loss", "decision_cost", "nonfloor_mae")
SUFFIXES = (
    "_marginal_covered",
    "_set_atom",
    "_set_empty",
    "_set_high_hi",
    "_set_high_lo",
    "_set_low_hi",
    "_set_low_lo",
    "_set_review",
    "_set_width",
)


def array_family(name: str) -> str:
    """Group an archive array by its derived quantity (point, set bound, coverage...)."""
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return suffix.lstrip("_")
    if name in ("raw_floor_probability", "calibrated_floor_probability", *EXACT_ARRAYS):
        return name
    return "point_prediction"


def classify_max_difference(max_abs: float | None, exact: bool = False) -> str:
    """identical, float_noise (< 1e-6), small (< 1e-3) or large."""
    if exact:
        return "identical"
    if max_abs is None or not math.isfinite(max_abs):
        return "large"
    if max_abs < FLOAT_NOISE:
        return "float_noise"
    if max_abs < SMALL_DIFFERENCE:
        return "small"
    return "large"


def compare_array(reference, candidate, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL, exact=False):
    """Compare two arrays; floats with tolerance, everything else exactly."""
    left, right = np.asarray(reference), np.asarray(candidate)
    result = {
        "elements": int(left.size),
        "reference_dtype": str(left.dtype),
        "candidate_dtype": str(right.dtype),
    }
    if left.shape != right.shape or left.dtype.kind != right.dtype.kind:
        return {**result, "kind": "incompatible", "status": "incompatible", "elements_unequal": -1}
    floating = left.dtype.kind == "f" and not exact
    if left.dtype.kind == "f":
        same = (left == right) | (np.isnan(left) & np.isnan(right))
    else:
        same = left == right
    unequal = int(left.size - np.count_nonzero(same))
    result.update(kind="float" if floating else "discrete", elements_unequal=unequal)
    if not floating:
        result["status"] = "identical" if unequal == 0 else "mismatch"
        return result
    with np.errstate(invalid="ignore"):
        delta = np.where(same, 0.0, np.abs(left.astype(float) - right.astype(float)))
    finite = np.isfinite(delta)
    close = np.isclose(right, left, atol=atol, rtol=rtol, equal_nan=True)
    measurable = bool(finite.all())
    result.update(
        max_abs=(float(delta.max()) if delta.size else 0.0) if measurable else None,
        median_abs=(float(np.median(delta)) if delta.size else 0.0) if measurable else None,
        median_abs_unequal=(float(np.median(delta[~same])) if unequal else 0.0)
        if measurable
        else None,
        elements_outside_tolerance=int(left.size - np.count_nonzero(close)),
        elements_above_float_noise=int(np.count_nonzero(~finite | (delta >= FLOAT_NOISE))),
    )
    if unequal == 0:
        result["status"] = "identical"
    elif result["elements_outside_tolerance"] == 0:
        result["status"] = "within_tolerance"
    else:
        result["status"] = "outside_tolerance"
    return result


def compare_archive(reference: Path, candidate: Path, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL):
    """Compare every array of two ``.npz`` archives."""
    with (
        np.load(reference, allow_pickle=False) as left,
        np.load(candidate, allow_pickle=False) as right,
    ):
        missing = sorted(set(left.files) ^ set(right.files))
        arrays = {
            name: compare_array(
                left[name], right[name], atol=atol, rtol=rtol, exact=name in EXACT_ARRAYS
            )
            for name in sorted(set(left.files) & set(right.files))
        }
    statuses = {value["status"] for value in arrays.values()}
    failed = missing or statuses & {"incompatible", "mismatch", "outside_tolerance"}
    return {
        "passed": not failed,
        "missing_or_unexpected_arrays": missing,
        "status_counts": {
            s: sum(v["status"] == s for v in arrays.values()) for s in sorted(statuses)
        },
        "arrays": arrays,
    }


def selection_key(row: dict) -> tuple[float, float, float]:
    """The lexicographic validation key of ``fmts_remedies.selection_key``, from a report row."""
    esa = row.get("esa_loss")
    return (
        float("inf") if esa is None else float(esa),
        float(row["decision_cost"]),
        float(row.get("nonfloor_mae") or 0.0),
    )


def key_margin(best, other) -> dict:
    """Relative gap between two lexicographic keys at their first differing component."""
    for index, (a, b) in enumerate(zip(best, other, strict=True)):
        if a == b:
            continue
        if math.isinf(a) or math.isinf(b):
            return {"component": index, "absolute": math.inf, "relative": math.inf}
        absolute = abs(b - a)
        return {
            "component": index,
            "absolute": absolute,
            "relative": absolute / max(abs(a), abs(b), 1e-12),
        }
    return {"component": None, "absolute": 0.0, "relative": 0.0}


def policy_margins(candidates, other_choice=None) -> dict:
    """Margins of the selected (minimum-key) policy over its runner-up and ``other_choice``."""
    keys = {tuple(row["parameters"]): selection_key(row["validation"]) for row in candidates}
    ranked = sorted(keys, key=lambda p: keys[p])
    best = ranked[0]
    runner_up = next((p for p in ranked[1:] if keys[p] != keys[best]), None)
    result = {
        "selected": list(best),
        "runner_up": None
        if runner_up is None
        else {"policy": list(runner_up), **key_margin(keys[best], keys[runner_up])},
        "exact_ties_with_selected": sum(keys[p] == keys[best] for p in ranked) - 1,
        "between_choices": None,
    }
    if other_choice is not None and tuple(other_choice) in keys:
        other = tuple(other_choice)
        result["between_choices"] = {
            "policy": list(other),
            "rank": ranked.index(other),
            **key_margin(keys[best], keys[other]),
        }
    return result


def threshold_margin(curve: dict) -> dict:
    """Relative gap between the best and second-best old-hurdle validation MAE."""
    ordered = sorted(curve.items(), key=lambda item: item[1])
    (best, a), (second, b) = ordered[0], ordered[1]
    return {
        "selected": float(best),
        "runner_up": float(second),
        "relative": abs(b - a) / max(abs(a), 1e-12),
    }


def compare_selection(reference_choice, candidate_choice, margins, min_margin):
    """match, near_tie (accepted) or flip (rejected) for one selected policy."""
    if list(reference_choice) == list(candidate_choice):
        return "match"
    known = [m for m in margins if m is not None]
    if known and all(m["relative"] < min_margin for m in known):
        return "near_tie"
    return "flip"


def summarize_selection_margins(selections, min_margin) -> dict:
    """Counts of changed policies that were near ties in the shipped selection."""
    changed = [s for s in selections if "decision_parameters" in s["changed"]]
    unchanged = [s for s in selections if "decision_parameters" not in s["changed"]]

    def relative(rows, field):
        values = [r[field]["relative"] for r in rows if r.get(field)]
        return sorted(values)

    flips = relative(changed, "reference_margin_to_refit_choice")
    stable = relative(unchanged, "reference_runner_up_margin")
    return {
        "min_margin": min_margin,
        "runs": len(selections),
        "decision_policy_changed": len(changed),
        "old_mae_threshold_changed": sum("old_mae_threshold" in s["changed"] for s in selections),
        "runs_with_any_selection_change": sum(bool(s["changed"]) for s in selections),
        "changed_policies_within_min_margin_in_reference": sum(v < min_margin for v in flips),
        "changed_policy_reference_margins": flips,
        "unchanged_policy_runner_up_margins_median": float(np.median(stable)) if stable else None,
        "unchanged_policies_within_min_margin": sum(v < min_margin for v in stable),
    }


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_directory(
    reference_dir: Path,
    candidate_dir: Path,
    atol=DEFAULT_ATOL,
    rtol=DEFAULT_RTOL,
    min_margin=DEFAULT_MIN_SELECTION_MARGIN,
) -> dict:
    """Tolerance verification of a refit output directory against the shipped archives.

    ``candidate_dir`` may hold the archives directly or in ``esa``/``simulation``
    subdirectories, as written by ``refit_compare.py --output-dir``.
    """
    reference_dir, candidate_dir = Path(reference_dir), Path(candidate_dir)
    expected = {p.name: p for p in reference_dir.glob("*_predictions.npz")}
    actual = {p.name: p for p in candidate_dir.rglob("*_predictions.npz")}
    errors = [f"missing archive: {n}" for n in sorted(expected.keys() - actual.keys())]
    errors += [f"unexpected archive: {n}" for n in sorted(actual.keys() - expected.keys())]
    archives, selections = {}, {}
    for name in sorted(expected.keys() & actual.keys()):
        result = compare_archive(expected[name], actual[name], atol=atol, rtol=rtol)
        archives[name] = {k: v for k, v in result.items() if k != "arrays"}
        archives[name]["failing_arrays"] = sorted(
            k
            for k, v in result["arrays"].items()
            if v["status"] in ("incompatible", "mismatch", "outside_tolerance")
        )
        if not result["passed"]:
            errors.append(
                f"{name}: {len(archives[name]['failing_arrays'])} array(s) out of tolerance"
            )
        label = name.removesuffix("_predictions.npz").rsplit("_", 1)[0]
        if label in selections:
            continue
        ref_report = reference_dir / f"{label}.json"
        cand_report = actual[name].with_name(f"{label}.json")
        if not ref_report.is_file() or not cand_report.is_file():
            errors.append(f"{label}: selection report missing")
            continue
        ref, cand = _read(ref_report)["selection"], _read(cand_report)["selection"]
        ref_choice, cand_choice = ref["decision_parameters"], cand["decision_parameters"]
        margins = [
            policy_margins(ref["candidates"], cand_choice)["between_choices"],
            policy_margins(cand["candidates"], ref_choice)["between_choices"],
        ]
        status = compare_selection(ref_choice, cand_choice, margins, min_margin)
        # The old hurdle threshold has no recorded validation curve: exact match only.
        old = "match" if ref["old_mae_threshold"] == cand["old_mae_threshold"] else "flip"
        selections[label] = {"decision_parameters": status, "old_mae_threshold": old}
        for field, value in selections[label].items():
            if value == "flip":
                errors.append(f"{label}: {field} changed beyond the near-tie margin")
    counts: dict[str, dict[str, int]] = {}
    for row in selections.values():
        for field, value in row.items():
            counts.setdefault(field, {}).setdefault(value, 0)
            counts[field][value] += 1
    return {
        "atol": atol,
        "rtol": rtol,
        "min_selection_margin": min_margin,
        "expected_archives": len(expected),
        "compared_archives": len(archives),
        "archives_within_tolerance": sum(a["passed"] for a in archives.values()),
        "selection_counts": counts,
        "passed": not errors,
        "errors": errors,
        "archives": archives,
        "selections": selections,
    }
