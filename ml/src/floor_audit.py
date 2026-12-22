"""Describe how the archive's -30 risk value relates to the released maximum-risk fields.

The output is counts, shares and sensitivity arithmetic. It assigns no confidence levels and
rejects no explanation, because messages within an event are dependent. The primary check
needs two released columns. If a covariance scaled by k gives
P(k) = (C / k) exp(-m^2 / 2k), the maximum is at k* = m^2 / 2, and dividing P(1) by P(k*)
leaves k* exp(1 - k*). The unscaled risk then follows from the released maximum and k*.
Agreement with a rule shows compatibility only. It does not identify the producer's code.
"""

import argparse
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.special import ive

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/floor_audit.json"
RAW = ROOT / "data/raw"
ARCHIVE_AUDIT = ROOT / "ml/artifacts/fmts_review/archive_audit.json"
ZENODO_PREFIX = "Collision Avoidance Challenge - Dataset/raw_data/raw_data_2015-2019"

FLOOR = -30.0
ATOM_ATOL = 1e-6
TOLERANCES = (0.0, 0.1, 0.5, 1.0)
SEED = 42
LN10 = np.log(10)
MU_EARTH = 3.986004418e14  # m^3/s^2
QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)
RISK_BANDS = (-30.0, -28.0, -25.0, -20.0, -15.0, -10.0, -6.0, 0.0)
IMPLIED_EDGES = (
    *(-np.inf, -100.0, -50.0, -40.0, -35.0, -32.0, -31.0, -30.5, -30.1, -30.0),
    *(-29.9, -29.5, -29.0, -28.0, -25.0, -20.0, -10.0, np.inf),
)
# Scaling-factor bands, half-open [low, high). The edges were set in the work plan. The atom
# lies wholly in the last band of the releases examined, which is an observation, not a rule.
K_EDGES = (0.0, 1.0, 10.0, 54.0, np.inf)
K_LABELS = ("0 to 1", "1 to 10", "10 to 54", "54 and above")
SHIFTS = (0.5, 1.0, 2.0, 5.0)
DEEP_REPORT = -25.0
EDGE_WINDOW = 0.05
REQUIRED = ("event_id", "time_to_tca", "risk", "max_risk_estimate", "max_risk_scaling")


# Reconstructions


def implied_risk(max_risk_estimate, max_risk_scaling):
    """Unscaled log10 risk implied by the released maximum. Invalid inputs give NaN."""
    maximum = np.asarray(max_risk_estimate, dtype=float)
    scaling = np.asarray(max_risk_scaling, dtype=float)
    valid = np.isfinite(maximum) & np.isfinite(scaling) & (scaling > 0)
    k = np.where(valid, scaling, 1.0)
    return np.where(valid, maximum + np.log10(k) + (1 - k) / LN10, np.nan)


def finite_body_log10(gradient_radius):
    """log10 mean of exp(-g.x) over a disc of radius R, as a function of |g|R.

    The mean is 2 I1(z) / z. It corrects a centre-point density for its first-order
    variation over the combined body and ignores the density's curvature.
    """
    z = np.asarray(gradient_radius, dtype=float)
    small = z < 1e-6
    safe = np.where(small, 1.0, z)
    return np.where(small, 0.0, (np.log(2 * ive(1, safe) / safe) + safe) / LN10)


def _position_covariance(frame, side):
    sigma = frame[[f"{side}_sigma_{axis}" for axis in "rtn"]].to_numpy(float)
    correlation = np.ones((len(frame), 3, 3))
    for i, j, name in ((0, 1, "ct_r"), (0, 2, "cn_r"), (1, 2, "cn_t")):
        correlation[:, i, j] = correlation[:, j, i] = frame[f"{side}_{name}"].to_numpy(float)
    return correlation * sigma[:, :, None] * sigma[:, None, :]


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def geometry_risk(frame):
    """Recompute risk from position, velocity, covariance and span, without max-risk fields."""
    position = frame[[f"relative_position_{axis}" for axis in "rtn"]].to_numpy(float)
    velocity = frame[[f"relative_velocity_{axis}" for axis in "rtn"]].to_numpy(float)
    radius = (frame["t_span"].to_numpy(float) + frame["c_span"].to_numpy(float)) / 2
    with np.errstate(all="ignore"):
        chaser_velocity = velocity.copy()
        chaser_velocity[:, 1] += np.sqrt(MU_EARTH / (frame["t_j2k_sma"].to_numpy(float) * 1e3))
        radial = np.tile([1.0, 0.0, 0.0], (len(frame), 1))
        normal = _unit(np.cross(radial, chaser_velocity))
        rotation = np.stack([radial, np.cross(normal, radial), normal], axis=2)
        chaser = rotation @ _position_covariance(frame, "c") @ rotation.transpose(0, 2, 1)
        combined = _position_covariance(frame, "t") + chaser

        along = _unit(velocity)
        helper = np.eye(3)[np.argmin(np.abs(along), axis=1)]
        first = _unit(np.cross(along, helper))
        plane = np.stack([first, np.cross(along, first)], axis=1)
        s = plane @ combined @ plane.transpose(0, 2, 1)
        x = np.einsum("nij,nj->ni", plane, position)
        det = s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] ** 2
        gradient = np.stack(
            [
                (s[:, 1, 1] * x[:, 0] - s[:, 0, 1] * x[:, 1]) / det,
                (s[:, 0, 0] * x[:, 1] - s[:, 0, 1] * x[:, 0]) / det,
            ],
            axis=1,
        )
        half_m2 = (x * gradient).sum(axis=1) / 2
        point = np.log10(radius**2 / 2) - np.log10(det) / 2 - half_m2 / LN10
        slope = np.linalg.norm(gradient, axis=1)
        orbital = np.sqrt(MU_EARTH / (frame["c_j2k_sma"].to_numpy(float) * 1e3))
        speed_ratio = np.linalg.norm(chaser_velocity, axis=1) / orbital
        valid = np.isfinite(point) & (det > 0) & (s[:, 0, 0] > 0) & (radius > 0) & (half_m2 >= 0)
        keep = np.where(valid, 1.0, np.nan)
        failure = np.select(
            [
                det <= 0,
                ~np.isfinite(point),
                s[:, 0, 0] <= 0,
                ~(radius > 0),
                half_m2 < 0,
            ],
            [
                "non_positive_determinant",
                "non_finite",
                "non_positive_variance",
                "non_positive_radius",
                "negative_quadratic_form",
            ],
            "none",
        )
        return pd.DataFrame(
            {
                "geometry": point * keep,
                "geometry_failure": failure,
                "finite_body": finite_body_log10(np.where(valid, slope * radius, np.nan)),
                "half_m2": half_m2 * keep,
                # log10 risk change for a shift of 0.05 * sqrt(2) m along the density
                # gradient, a half step on both plane axes. Positions are released in steps
                # of 0.1 m. This is a scale for sorting rows, not a bound on rounding error.
                "rounding_sensitivity": slope * np.hypot(0.05, 0.05) / LN10 * keep,
                "chaser_speed_ratio": speed_ratio,
            },
            index=frame.index,
        )


# Counting helpers


def rate(mask):
    mask = np.asarray(mask, dtype=bool)
    count, total = int(mask.sum()), int(mask.size)
    return {
        "count": count,
        "of": total,
        "share": count / total if total else None,
    }


def error_summary(error, tails=False):
    """Quantiles and share within each tolerance. Tails add extreme quantiles and signed shares."""
    error = np.asarray(error, dtype=float)
    finite = error[np.isfinite(error)]
    if not finite.size:
        return {"rows": int(error.size), "finite": 0}
    values = np.quantile(finite, QUANTILES).tolist()
    result = {
        "rows": int(error.size),
        "finite": int(finite.size),
        "quantiles": dict(zip(map(str, QUANTILES), values, strict=True)),
        "within": {str(t): float(np.mean(np.abs(finite) <= t)) for t in TOLERANCES[1:]},
    }
    if tails:
        result["extreme_quantiles"] = {
            str(q): float(np.quantile(finite, q)) for q in (0.001, 0.999)
        }
        result["overestimated_by_more_than"] = {
            str(t): float(np.mean(finite > t)) for t in TOLERANCES
        }
        result["underestimated_by_more_than"] = {
            str(t): float(np.mean(finite < -t)) for t in TOLERANCES
        }
    return result


def scaling_band(scaling):
    scaling = np.asarray(scaling, dtype=float)
    valid = np.isfinite(scaling) & (scaling > 0)
    label = np.array(K_LABELS)[np.digitize(np.where(valid, scaling, 1.0), K_EDGES[1:-1])]
    return np.where(valid, label, "invalid")


def describe(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"finite": 0}
    return {
        "finite": int(values.size),
        "minimum": float(values.min()),
        "quantiles": dict(
            zip(map(str, QUANTILES), np.quantile(values, QUANTILES).tolist(), strict=True)
        ),
        "maximum": float(values.max()),
    }


def prepare(frame):
    """Order messages within events and label them. Invalid risks stay visible in the counts."""
    missing = [name for name in REQUIRED if name not in frame]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if frame.empty or frame[["event_id", "time_to_tca"]].isna().any(axis=None):
        raise ValueError("every message needs an event ID and a time to closest approach")
    table = frame.reset_index(drop=True).sort_values(
        ["event_id", "time_to_tca"], ascending=[True, False], kind="stable"
    )
    table["row"] = table.index
    table.reset_index(drop=True, inplace=True)
    risk = table["risk"].to_numpy(float)
    finite = np.isfinite(risk)
    table["implied"] = implied_risk(table["max_risk_estimate"], table["max_risk_scaling"])
    table["atom"] = finite & (np.abs(risk - FLOOR) <= ATOM_ATOL)
    table["below"] = finite & (risk < FLOOR - ATOM_ATOL)
    table["non_atom"] = finite & (risk > FLOOR + ATOM_ATOL)
    table["error"] = np.where(finite, table["implied"] - risk, np.nan)
    table["k_band"] = scaling_band(table["max_risk_scaling"])
    table["final"] = ~table["event_id"].duplicated(keep="last")
    return table


def decision_tolerance(table):
    """Describe where the posthoc tolerance came from and whether it covers the quantile."""
    above = table["non_atom"] & np.isfinite(table["error"])
    near = above & table["k_band"].isin(table.loc[table["atom"], "k_band"].unique())
    pool = near if near.any() else above
    error = table.loc[pool, "error"]
    everything = table.loc[above, "error"]
    needed = float(error.quantile(0.999)) if len(error) else None
    chosen = next((t for t in TOLERANCES if needed is not None and t >= needed), TOLERANCES[-1])
    return {
        "error_quantile_0.999": needed,
        "non_atom_rows_used": len(error),
        "scaling_bands_used": sorted(table.loc[pool, "k_band"].unique().tolist()),
        "used_all_above_floor_as_fallback": not near.any(),
        "error_quantile_0.999_all_non_atom": (
            float(everything.quantile(0.999)) if len(everything) else None
        ),
        "tolerance": chosen,
        "covers_empirical_quantile": chosen >= needed if needed is not None else None,
    }


# Explanations


def sentinel_sensitivity(atom, implied, tolerance):
    """Divide the flagged atom share by the table's detection share. Arithmetic, not a bound.

    The ratio equals the share of a geometry-independent sentinel only if the sentinel's
    realized detection share equals the table's, which cannot be checked.
    """
    usable = np.isfinite(implied)
    above = usable & (implied > FLOOR + tolerance)
    flagged = int(np.sum(atom & above))
    untestable = int(np.sum(atom & ~usable))
    atoms = int(atom.sum())
    share = (flagged + untestable) / atoms if atoms else None
    # Treat unknowns as undetected for the baseline and as detected among atom rows.
    baseline = rate(above)
    return {
        "atoms": atoms,
        "flagged_atoms": flagged,
        "untestable_atoms": untestable,
        "flagged_or_untestable_share": share,
        "baseline_detection": baseline,
        "untestable_baseline_rows": int((~usable).sum()),
        "ratio_to_baseline_detection_share": (
            min(1.0, share / baseline["share"]) if atoms and baseline["share"] else None
        ),
    }


def explain(table, tolerance):
    """Tabulate discrepancies and near-floor fit for simple recording rules."""
    risk, implied = table["risk"].to_numpy(float), table["implied"].to_numpy(float)
    atom = table["atom"].to_numpy(bool)
    valid_risk = np.isfinite(risk)
    usable = np.isfinite(implied)
    above_floor = table["non_atom"].to_numpy(bool)

    near = usable & valid_risk & (np.abs(implied - FLOOR) <= 1)
    hard_error = np.abs(risk[near] - np.maximum(FLOOR, implied[near]))
    additive = np.logaddexp(implied[near] * LN10, FLOOR * LN10) / LN10
    additive_error = np.abs(risk[near] - additive)
    paired = hard_error != additive_error
    start = FLOOR + tolerance
    additive_atom_edge = FLOOR + np.log10(np.expm1(LN10 * ATOM_ATOL))
    return {
        "tolerance": tolerance,
        "above_floor_reconstruction_overestimate": rate(
            (implied - risk > tolerance)[above_floor & usable]
        ),
        "rows_reported_below_minus30": int(table["below"].sum()),
        "closer_to_hard_than_additive_within_1_of_minus30": rate(
            (hard_error < additive_error)[paired]
        ),
        "near_floor_equal_fit_rows": int((~paired).sum()),
        "atom_rows_where_additive_floor_would_show": int(
            np.sum(atom & usable & (implied > additive_atom_edge))
        ),
        "atom_share_implied_within_0.5_above_tolerance": rate(
            atom[valid_risk & usable & (implied > start) & (implied <= start + 0.5)]
        ),
        "smallest_above_floor_report": (
            float(risk[above_floor].min()) if above_floor.any() else None
        ),
        "independent_sentinel_sensitivity": sentinel_sensitivity(
            atom[valid_risk], implied[valid_risk], tolerance
        ),
    }


def stratified_sentinel(table, column, tolerance):
    """Let the baseline vary across strata, including missing categories.

    The pooled value is the atom-weighted mean of the stratum ratios, with 1 for strata
    whose ratio is undefined. Like each stratum ratio, it is arithmetic, not a bound.
    """
    rows, weighted, atoms = [], 0.0, 0
    for name, group in table.groupby(column, dropna=False, observed=True):
        if not group["atom"].any():
            continue
        group = group[np.isfinite(group["risk"])]
        result = sentinel_sensitivity(
            group["atom"].to_numpy(bool), group["implied"].to_numpy(float), tolerance
        )
        ratio = result["ratio_to_baseline_detection_share"]
        weighted += (ratio if ratio is not None else 1.0) * result["atoms"]
        atoms += result["atoms"]
        rows.append(
            [name, len(group), result["atoms"], result["flagged_atoms"],
             result["untestable_atoms"], result["baseline_detection"]["share"], ratio]
        )  # fmt: skip
    return {
        "columns": [
            column,
            "finite_report_rows",
            "atoms",
            "flagged_atoms",
            "untestable_atoms",
            "baseline_detection_share",
            "ratio_to_baseline_detection_share",
        ],  # fmt: skip
        "pooled_ratio_to_baseline_detection_share": weighted / atoms if atoms else None,
        "rows": rows,
    }


def message_sets(table):
    order = np.random.default_rng(SEED).permutation(len(table))
    chosen = table["event_id"].iloc[order].drop_duplicates().index
    return {
        "all_messages": table,
        "final_message_per_event": table[table["final"]],
        "random_message_per_event": table.loc[np.sort(chosen)],
    }


def contradiction_counts(table, estimate):
    """Atom rows placed above -30 + t, beside how often a non-atom row is placed there."""
    value = table[estimate].to_numpy(float)
    known = np.isfinite(value)
    atom, non_atom = table["atom"].to_numpy(bool), table["non_atom"].to_numpy(bool)
    error = value - table["risk"].to_numpy(float)
    return {
        "atom_rows_without_estimate": int(np.sum(atom & ~known)),
        "non_atom_rows_without_estimate": int(np.sum(non_atom & ~known)),
        "by_tolerance": {
            str(t): {
                "atom_above": rate((value > FLOOR + t)[atom & known]),
                "non_atom_above": rate((value > FLOOR + t)[non_atom & known]),
                "non_atom_overestimated_by_more": rate((error > t)[non_atom & known]),
            }
            for t in TOLERANCES
        },
    }


def residual_sensitivity(table, tolerance):
    """Divide the flagged atom share by proxy detection shares. Arithmetic, not a bound.

    An atom with latent risk -30 + s is flagged when its residual exceeds tolerance - s. The
    above-floor pools give the proxy share of residuals above tolerance - s.
    """
    atom, above_floor = table["atom"], table["non_atom"]
    known = np.isfinite(table["implied"])
    flagged = int((atom & known & (table["implied"] > FLOOR + tolerance)).sum())
    untestable = int((atom & ~known).sum())
    atoms = int(atom.sum())
    possible_share = (flagged + untestable) / atoms if atoms else None
    near = above_floor & table["k_band"].isin(table.loc[atom, "k_band"].unique())
    pools = {
        "above_floor_in_atom_bands": table.loc[near, "error"],
        f"above_floor_in_atom_bands_reported_at_most_{DEEP_REPORT:g}": table.loc[
            near & (table["risk"] <= DEEP_REPORT), "error"
        ],
    }
    result = {
        "atoms": atoms,
        "flagged_atoms": flagged,
        "untestable_atoms": untestable,
        "flagged_or_untestable_share": possible_share,
    }
    for name, error in pools.items():
        rows = []
        finite = np.isfinite(error)
        for shift in SHIFTS:
            detection = rate(finite & (error > tolerance - shift))
            share = detection["share"]
            ratio = (
                min(1.0, possible_share / share) if possible_share is not None and share else None
            )
            rows.append([shift, detection["count"], share, ratio])
        result[name] = {
            "rows": len(error),
            "rows_without_residual": int((~finite).sum()),
            "columns": [
                "shift",
                "proxy_detections",
                "proxy_detection_share",
                "ratio_to_proxy_detection_share",
            ],  # fmt: skip
            "values": rows,
        }
    return result


def maximum_contradictions(table):
    """Reported risk above the released maximum, which should not happen if k = 1 is searched."""
    finite = np.isfinite(table["risk"]) & np.isfinite(table["max_risk_estimate"])
    excess = (table["risk"] - table["max_risk_estimate"]).to_numpy(float)
    atom, non_atom = (
        table["atom"].to_numpy(bool) & finite,
        table["non_atom"].to_numpy(bool) & finite,
    )
    bands = table["k_band"].to_numpy()
    return {
        "atom_rows_with_maximum_below_minus30": int(
            np.sum(atom & (table["max_risk_estimate"].to_numpy(float) < FLOOR))
        ),
        "largest_excess": {
            "atom": float(excess[atom].max()) if atom.any() else None,
            "non_atom": float(excess[non_atom].max()) if non_atom.any() else None,
        },
        "reported_above_maximum_by_tolerance": {
            str(t): {"atom": rate((excess > t)[atom]), "non_atom": rate((excess > t)[non_atom])}
            for t in TOLERANCES
        },
        "non_atom_reported_above_maximum_by_scaling_band": {
            label: rate((excess > 0)[non_atom & (bands == label)]) for label in K_LABELS
        },
        "final_messages_non_atom_above_maximum": rate(
            (excess > 0)[non_atom & table["final"].to_numpy(bool)]
        ),
    }


def atom_maximum_range(table):
    """Where the released maximum and scaling sit on atom rows, beside the other rows."""
    atom, non_atom = table["atom"], table["non_atom"]
    scaling = table["max_risk_scaling"]
    smallest = float(scaling[atom].min()) if atom.any() else None
    pools = {
        "atom": table[atom],
        "non_atom_in_atom_bands": table[
            non_atom & table["k_band"].isin(table.loc[atom, "k_band"].unique())
        ],
        "non_atom": table[non_atom],
    }
    result = {
        "smallest_scaling_on_atom": smallest,
        "scaling_band_counts": {
            label: {
                "atom": int((atom & (table["k_band"] == label)).sum()),
                "non_atom": int((non_atom & (table["k_band"] == label)).sum()),
            }
            for label in (*K_LABELS, "invalid")
        },
    }
    if smallest is not None:
        above = scaling >= smallest
        result["atom_share_of_finite_risk_rows_with_scaling_at_least_atom_minimum"] = rate(
            atom[above & (atom | non_atom)]
        )
    for name, part in pools.items():
        result[name] = {
            "max_risk_estimate": describe(part["max_risk_estimate"]),
            "max_risk_scaling": describe(part["max_risk_scaling"]),
            "implied": describe(part["implied"]),
            "maximum_minus_reported": describe(part["max_risk_estimate"] - part["risk"]),
        }
    return result


def near_edges(table):
    """Rows within a window of each edge: -30 on either scale, and the scaling band edges."""
    atom, non_atom = table["atom"], table["non_atom"]
    implied, risk = table["implied"], table["risk"]
    scaling = table["max_risk_scaling"]
    return {
        "implied_above_minus30_by_at_most": {
            str(t): {
                "atom": int((atom & (implied > FLOOR) & (implied <= FLOOR + t)).sum()),
                "non_atom": int((non_atom & (implied > FLOOR) & (implied <= FLOOR + t)).sum()),
            }
            for t in TOLERANCES[1:]
        },
        "implied_below_minus30_by_at_most": {
            str(t): {
                "atom": int((atom & (implied <= FLOOR) & (implied >= FLOOR - t)).sum()),
                "non_atom": int((non_atom & (implied <= FLOOR) & (implied >= FLOOR - t)).sum()),
            }
            for t in TOLERANCES[1:]
        },
        "non_atom_reported_above_minus30_by_at_most": {
            str(t): int((non_atom & (risk <= FLOOR + t)).sum()) for t in TOLERANCES[1:]
        },
        f"scaling_within_{EDGE_WINDOW:.0%}_of_band_edge": {
            f"{edge:g}": {
                "atom": int(
                    (
                        atom
                        & scaling.between(
                            edge * (1 - EDGE_WINDOW), edge * (1 + EDGE_WINDOW), "left"
                        )
                    ).sum()
                ),
                "non_atom": int(
                    (
                        non_atom
                        & scaling.between(
                            edge * (1 - EDGE_WINDOW), edge * (1 + EDGE_WINDOW), "left"
                        )
                    ).sum()
                ),
            }
            for edge in K_EDGES[1:-1]
        },
    }


def tolerance_split(table):
    """Pick the tolerance on one random half of events and test the other half.

    Both directions are exploratory, with the tolerance grid and bands chosen on this archive.
    """
    events = table["event_id"].unique()
    order = np.random.default_rng(SEED).permutation(len(events))
    first = np.zeros(len(events), dtype=bool)
    first[order[: len(events) // 2]] = True
    in_first = table["event_id"].isin(events[first])
    result = {}
    for name, fit, test in (
        ("first_to_second", in_first, ~in_first),
        ("second_to_first", ~in_first, in_first),
    ):
        chosen = decision_tolerance(table[fit])
        held = table[test]
        flagged = held["atom"] & (held["implied"] > FLOOR + chosen["tolerance"])
        result[name] = {
            "tolerance": chosen["tolerance"],
            "covers_empirical_quantile": chosen["covers_empirical_quantile"],
            "error_quantile_0.999": chosen["error_quantile_0.999"],
            "fit_events": int(table.loc[fit, "event_id"].nunique()),
            "held_out_events": int(held["event_id"].nunique()),
            "held_out_untestable_atoms": int((held["atom"] & ~np.isfinite(held["implied"])).sum()),
            "held_out_atoms": int(held["atom"].sum()),
            "held_out_contradictions": int(flagged.sum()),
            "held_out_contradictions_at_tolerance_0": int(
                (held["atom"] & (held["implied"] > FLOOR)).sum()
            ),
        }
    return result


def dependence(table):
    """Event-level counts, because messages within an event are not independent."""
    atom = table[table["atom"]]
    per_event = atom.groupby("event_id").size()
    return {
        "events_with_atom": int(len(per_event)),
        # Contradiction counts below treat an atom without an implied value as unflagged.
        "events_with_atom_without_implied": int(
            atom.loc[atom["implied"].isna(), "event_id"].nunique()
        ),
        "atom_messages_per_event_with_atom": describe(per_event),
        "events_with_atom_contradiction": {
            str(t): rate(
                (atom["implied"] > FLOOR + t).groupby(atom["event_id"]).any().to_numpy(bool)
            )
            for t in TOLERANCES
        },
        "events_with_non_atom_implied_at_most_minus30": int(
            table.loc[table["non_atom"] & (table["implied"] <= FLOOR), "event_id"].nunique()
        ),
    }


def implied_bands(table):
    rows = []
    for low, high in zip(IMPLIED_EDGES[:-1], IMPLIED_EDGES[1:], strict=True):
        part = table[(table["implied"] > low) & (table["implied"] <= high)]
        other = part[part["non_atom"]]
        rows.append(
            [
                None if np.isinf(low) else low,
                None if np.isinf(high) else high,
                len(part),
                int(part["atom"].sum()),
                len(other),
                float(-other["error"].median()) if len(other) else None,
            ]
        )
    return {
        "columns": [
            *("implied_above", "implied_at_most", "messages", "atom", "non_atom"),
            "median_reported_minus_implied_non_atom",
        ],
        "rows": rows,
    }


def reports_above_floor(table):
    risk = np.sort(table.loc[table["non_atom"], "risk"].to_numpy(float))
    window = risk[risk < FLOOR + 2]
    edges = np.round(np.arange(21) * 0.1 + FLOOR, 1)
    return {
        "exactly_minus30": int((table["risk"] == FLOOR).sum()),
        "smallest_non_atom": risk[:5].tolist(),
        "counts_per_0.1_from_minus30_to_minus28": np.histogram(window, edges)[0].tolist(),
        "largest_spacing_from_minus30_to_minus28": float(
            np.diff(np.concatenate([[FLOOR], window, [FLOOR + 2]])).max()
        ),
    }


def transitions(table):
    """Consecutive messages, with checks for a geometry carried over unchanged."""
    same = (table["event_id"] == table["event_id"].shift()).to_numpy()
    finite = np.isfinite(table["risk"])
    same &= (finite & finite.shift(fill_value=False)).to_numpy()
    positions = np.flatnonzero(same)
    now, before = table.iloc[positions], table.iloc[positions - 1]
    previous, current = before["atom"].to_numpy(bool), now["atom"].to_numpy(bool)

    def unchanged(names):
        return (now[names].to_numpy(float) == before[names].to_numpy(float)).all(axis=1)

    encounter = ["miss_distance", "relative_speed"]
    identical = {"identical_maximum_fields": unchanged(["max_risk_estimate", "max_risk_scaling"])}
    if set(encounter) <= set(table.columns):
        identical["identical_miss_distance_and_speed"] = unchanged(encounter)
    result = {"pairs": len(now)}
    for name, mask in (
        ("into_atom", ~previous & current),
        ("out_of_atom", previous & ~current),
        ("stay_atom", previous & current),
        ("stay_non_atom", ~previous & ~current),
    ):
        result[name] = {
            "pairs": int(mask.sum()),
            "previous_implied_at_most_minus30": int((before["implied"][mask] <= FLOOR).sum()),
            "current_implied_at_most_minus30": int((now["implied"][mask] <= FLOOR).sum()),
            **{key: int(value[mask].sum()) for key, value in identical.items()},
        }
    return result


def missingness(table, columns):
    """Missing cells by stratum, grouping columns that are missing on the same rows."""
    groups = {}
    for name in columns:
        mask = table[name].isna().to_numpy()
        if mask.any():
            groups.setdefault(mask.tobytes(), (mask, []))[1].append(name)
    atom, non_atom = table["atom"].to_numpy(bool), table["non_atom"].to_numpy(bool)
    implied = table["implied"].to_numpy(float)
    return [
        {
            "columns": names,
            "atom_missing": int(mask[atom].sum()),
            "atom_share": float(mask[atom].mean()) if atom.any() else None,
            "non_atom_missing": int(mask[non_atom].sum()),
            "non_atom_share": float(mask[non_atom].mean()) if non_atom.any() else None,
            "atom_missing_with_implied_at_most_minus30": int((implied[atom & mask] <= FLOOR).sum()),
        }
        for mask, names in groups.values()
    ]


def exceptions(table):
    """Every non-atom message implied at or below -30. None is dropped."""
    part = table[table["non_atom"] & (table["implied"] <= FLOOR)].sort_values("row")
    names = [
        *("row", "event_id", "time_to_tca", "mission_id", "c_object_type", "final", "risk"),
        *("max_risk_estimate", "max_risk_scaling", "implied", "implied_finite_body"),
        *("geometry", "miss_distance", "relative_speed"),
    ]
    corrected = part["implied_finite_body"] - part["risk"]
    slow = part["relative_speed"] < 1000
    return {
        "messages": len(part),
        "events": int(part["event_id"].nunique()),
        "final_messages": int(part["final"].sum()),
        "relative_speed_below_1000_m_s": int(slow.sum()),
        **{
            f"by_{name}": {
                str(key): int(value)
                for key, value in part[name].value_counts().sort_index().items()
            }
            for name in ("mission_id", "c_object_type")
        },
        "implied_minus_reported": error_summary(part["error"]),
        "finite_body": {
            "above_minus30": int((part["implied_finite_body"] > FLOOR).sum()),
            "all": error_summary(corrected),
            "relative_speed_below_1000_m_s": error_summary(corrected[slow]),
            "relative_speed_at_least_1000_m_s": error_summary(corrected[~slow]),
        },
        "columns": names,
        "rows": part[names].to_numpy(object).tolist(),
    }


# Whole-table audits


def audit_messages(frame):
    """Audit any message table that has the five required columns."""
    table = prepare(frame)
    chosen = decision_tolerance(table)
    atom = table["atom"]
    signature = ["risk", "max_risk_estimate", "max_risk_scaling"]
    recurring = table.duplicated(signature, keep=False)
    distinct_events = table.loc[recurring, [*signature, "event_id"]].drop_duplicates()
    shared = distinct_events.duplicated(signature, keep=False)
    return table, {
        "counts": {
            "rows": len(table),
            "events": int(table["event_id"].nunique()),
            "atom_rows": int(atom.sum()),
            "non_atom_rows": int(table["non_atom"].sum()),
            "below_minus30_rows": int(table["below"].sum()),
            "invalid_risk_rows": int((~np.isfinite(table["risk"])).sum()),
            "atom_rows_without_implied": int((atom & table["implied"].isna()).sum()),
            "non_atom_rows_without_implied": int(
                (table["non_atom"] & table["implied"].isna()).sum()
            ),
            "atom_final_messages": int((atom & table["final"]).sum()),
            "events_with_an_atom_message": int(table.loc[atom, "event_id"].nunique()),
            "tied_message_times": int(table.duplicated(["event_id", "time_to_tca"]).sum()),
            "messages_sharing_risk_and_maximum_fields": int(recurring.sum()),
            "events_sharing_a_risk_and_maximum_signature_with_another_event": int(
                distinct_events.loc[shared, "event_id"].nunique()
            ),
        },
        "decision_tolerance": chosen,
        "message_sets": {
            name: {
                "messages": len(part),
                "contradictions": contradiction_counts(part, "implied"),
                "explanations": explain(part, chosen["tolerance"]),
            }
            for name, part in message_sets(table).items()
        },
        "atom_rows_implied_above_minus30": {
            "columns": ["row", "event_id", "implied"],
            "rows": table.loc[atom & (table["implied"] > FLOOR), ["row", "event_id", "implied"]]
            .to_numpy(object)
            .tolist(),
        },
        "maximum_contradictions": maximum_contradictions(table),
        "atom_maximum_range": atom_maximum_range(table),
        "near_edges": near_edges(table),
        "residual_sensitivity": residual_sensitivity(table, chosen["tolerance"]),
        "tolerance_split_by_event": tolerance_split(table),
        "dependence": dependence(table),
        "sentinel_by_scaling_band": {
            "all_messages": stratified_sentinel(table, "k_band", chosen["tolerance"]),
            "final_messages": stratified_sentinel(
                table[table["final"]], "k_band", chosen["tolerance"]
            ),
        },
        "median_implied_on_atom": float(table.loc[atom, "implied"].median()),
        "implied_bands": implied_bands(table),
        "reports_above_minus30": reports_above_floor(table),
        "transitions": transitions(table),
    }


def reconstruction_report(table):
    part = table[table["non_atom"]]
    risk = part["risk"].to_numpy(float)
    scaling = part["max_risk_scaling"].to_numpy(float)
    # The release does not say whether its factor scales covariance or sigma. Test both.
    with np.errstate(over="ignore", invalid="ignore"):
        sigma_reading = implied_risk(
            part["max_risk_estimate"], np.where(scaling > 0, scaling**2, np.nan)
        )
    plain_error = part["error"].to_numpy(float)
    corrected = part["implied_finite_body"].to_numpy(float) - risk
    geometry = part["geometry"].to_numpy(float) - risk
    slow = part["relative_speed"].to_numpy(float) < 1000
    eccentric = part["t_j2k_ecc"].to_numpy(float) > 0.01
    sensitive = part["rounding_sensitivity"].to_numpy(float) >= 0.001
    ratio = table["half_m2"] / table["max_risk_scaling"]
    released = table["mahalanobis_distance"] ** 2 / 2 / table["max_risk_scaling"]

    bands = part["k_band"].to_numpy()
    failure = table["geometry_failure"]

    def by_band(error, **options):
        return {
            label: error_summary(error[bands == label], **options)
            for label in (*K_LABELS, "invalid")
        }

    def by_risk(error):
        return {
            f"{low} to {high}": error_summary(error[(risk > low) & (risk <= high)])
            for low, high in zip(RISK_BANDS[:-1], RISK_BANDS[1:], strict=True)
        }

    return {
        "error": "reconstructed minus reported, non-atom messages",
        "implied": {
            "all": error_summary(plain_error),
            "k_below_1": error_summary(plain_error[scaling < 1]),
            "k_at_least_1": error_summary(plain_error[scaling >= 1]),
            "by_reported_risk": by_risk(plain_error),
        },
        "by_scaling_band": {
            "implied": by_band(plain_error, tails=True),
            "implied_finite_body": by_band(corrected, tails=True),
            "geometry": by_band(geometry, tails=True),
            "implied_if_factor_scaled_sigma": by_band(sigma_reading - risk, tails=True),
        },
        "geometry_failures": {
            reason: {
                "atom": int((table["atom"] & (failure == reason)).sum()),
                "non_atom": int((table["non_atom"] & (failure == reason)).sum()),
            }
            for reason in sorted(failure.unique())
        },
        "implied_if_factor_scaled_sigma": error_summary(sigma_reading - risk),
        "implied_finite_body": {
            "all": error_summary(corrected),
            "by_reported_risk": by_risk(corrected),
        },
        "geometry": {
            "all": error_summary(geometry),
            "with_finite_body": error_summary(geometry + part["finite_body"].to_numpy(float)),
            "relative_speed_below_1000_m_s": error_summary(geometry[slow]),
            "target_eccentricity_above_0.01": error_summary(geometry[eccentric]),
            "rounding_sensitivity_at_least_0.001": error_summary(geometry[sensitive]),
            "rounding_sensitivity_below_0.001": error_summary(geometry[~sensitive]),
        },
        "scaling_factor_against_half_m2_all_messages": {
            "geometry_half_m2_over_k": {
                str(q): float(ratio.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
            },
            "released_half_mahalanobis_squared_over_k_minimum": float(released.min()),
            "released_half_mahalanobis_squared_below_0.999_k": int((released < 0.999).sum()),
        },
        "chaser_speed_over_its_circular_speed": {
            str(q): float(table["chaser_speed_ratio"].quantile(q)) for q in QUANTILES
        },
    }


def audit_archive(frame):
    geometry = geometry_risk(frame)
    table, report = audit_messages(frame)
    row_order = table["row"].to_numpy()
    for column in geometry:
        table[column] = geometry[column].to_numpy()[row_order]
    table["implied_finite_body"] = table["implied"] + table["finite_body"]
    final = table[table["final"]]
    tolerance = report["decision_tolerance"]["tolerance"]
    report["sentinel_by_stratum_final_messages"] = {
        name: stratified_sentinel(final, name, tolerance)
        for name in ("mission_id", "c_object_type")
    }
    report["reconstruction"] = reconstruction_report(table)
    report["secondary_contradictions"] = {
        name: {
            "all_messages": contradiction_counts(table, name),
            "final_message_per_event": contradiction_counts(final, name),
        }
        for name in ("geometry", "implied_finite_body")
    }
    report["non_atom_implied_at_most_minus30"] = exceptions(table)
    report["missingness"] = missingness(table, frame.columns)
    return report


# Input and output


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_archives():
    provenance = json.loads((ROOT / "data/PROVENANCE.md").read_text(encoding="utf-8"))
    hashes = {}
    for name in ("zenodo_4463683.zip", "train_data.zip"):
        hashes[name] = sha256(RAW / name)
        if hashes[name] != provenance[name]["sha256"]:
            raise ValueError(f"{name} does not match data/PROVENANCE.md")
    with zipfile.ZipFile(RAW / "zenodo_4463683.zip") as bundle:
        with bundle.open(f"{ZENODO_PREFIX}.gz") as member, gzip.open(member) as handle:
            raw = pd.read_csv(handle, low_memory=False)
    with zipfile.ZipFile(RAW / "train_data.zip") as bundle, bundle.open("train_data.csv") as handle:
        train = pd.read_csv(handle, low_memory=False)
    return hashes, {"zenodo_raw": raw, "kelvins_train": train}


def unmatched_to_train(raw, train):
    """Raw rows that are not uniquely matched to a training row.

    Event IDs were renumbered, so matching uses the message features that survived, as in
    scripts/audit_fmts_sources.py. Keys must be complete and unique in each table.
    Unresolved rows stay in the subset.
    """
    keys = ["time_to_tca", "mission_id", "miss_distance", "relative_speed"]
    raw_keys = raw[keys].assign(raw_row=np.arange(len(raw)))
    unique = raw_keys.dropna(subset=keys).drop_duplicates(keys, keep=False)
    training_keys = train[keys].dropna().drop_duplicates(keep=False)
    matched = unique.merge(training_keys, on=keys, validate="one_to_one")["raw_row"]
    retained = np.ones(len(raw), dtype=bool)
    retained[matched.to_numpy()] = False
    return raw.iloc[retained], len(matched)


def check_counts(counts, recorded):
    """Stop if the table differs from the one described in archive_audit.json."""
    names = {
        "rows": "rows",
        "events": "events",
        "atom_rows": "minus30_rows",
        "below_minus30_rows": "below_minus30_rows",
        "invalid_risk_rows": "missing_risk_rows",
    }
    for ours, theirs in names.items():
        if counts[ours] != recorded[theirs]:
            raise ValueError(f"{ours}: found {counts[ours]}, archive audit has {recorded[theirs]}")


NOTES = {
    "status": (
        "Exploratory. The archive was inspected before these checks and decision rules were "
        "written. The finite-body correction was added after seeing the exceptions. The scaling "
        "bands, maximum, edge, circularity, dependence, overlap and residual-sensitivity "
        "sections, and the choice to take the tolerance from the bands holding the atom, were "
        "added after the first results were seen. Every number is a count, a share, a quantile "
        "or sensitivity arithmetic. None is a confidence level, an interval or a test."
    ),
    "formula": "implied = max_risk_estimate + log10(k) + (1 - k) / ln(10), k = max_risk_scaling",
    "derivation": (
        "For covariance scaled by k, P(k) = (C / k) exp(-m^2 / (2k)). Setting d ln P / dk = 0 "
        "gives the unique interior maximum k* = m^2 / 2 for m > 0. "
        "Then P(1) / P(k*) = k* exp(1 - k*)."
    ),
    "sources": {
        "derivation": "Own algebra, checked against a numerical maximum in test_floor_audit.py.",
        "field_definitions": (
            "raw_data_2015-2019.txt in Zenodo record 4463683: max_risk_estimate is the 'maximum "
            "collision probability obtained by scaling combined covariance', max_risk_scaling the "
            "'scaling factor used to compute maximum collision probability', risk a "
            "'self-computed value', x_span the 'size used by the collision risk computation "
            "algorithm'. The text does not say whether the factor scales covariance or sigma."
        ),
        "related_publication": (
            "Alfano (2005), Relating Position Uncertainty to Maximum Conjunction Probability, "
            "doi:10.1007/BF03546350. Only the Crossref metadata was checked, not the full text."
        ),
    },
    "assumptions": {
        "implied": [
            "short encounter, so risk is a two-dimensional integral in the encounter plane",
            "Gaussian position error and one factor scaling the whole combined covariance",
            "density constant over the combined body",
            "the released factor is the unconstrained maximiser, not a capped or gridded value",
            "C does not depend on k: only the covariance scale changes, not the miss vector, "
            "radius or geometry",
            "k scales the combined covariance. The reading in which it scales sigma is tested in "
            "reconstruction.implied_if_factor_scaled_sigma",
            "m is the Mahalanobis distance of the miss vector in the encounter plane. The released "
            "mahalanobis_distance is not used. See reconstruction for how half its square compares "
            "with k",
        ],
        "geometry": [
            "relative vectors are chaser minus target in the target radial-transverse-normal frame",
            "near-circular target whose speed is sqrt(mu / semi-major axis)",
            "shared radial direction for both objects and independent position errors",
            "combined radius (t_span + c_span) / 2, reading each span as a diameter as the "
            "field text's 'minimum 2 m diameter assumed for the chaser' suggests, and density "
            "constant over the body",
        ],
        "finite_body": [
            "log density varies linearly over a disc with the combined radius above",
            "the released risk used the same radius and covariance",
        ],
    },
    "diagnostics": {
        "atom_definition": (
            "The atom is within 1e-6 log10 units of -30. Residual summaries use reports above "
            "that window as their non-atom reference. Counts track below-floor and invalid "
            "reports separately."
        ),
        "tolerance": (
            "Select the smallest of 0, 0.1, 0.5 and 1.0 covering the empirical 99.9th percentile "
            "of finite implied-minus-reported residuals above the atom window in the atom's "
            "scaling bands. Fall back to all finite residuals above the window if needed. Use "
            "1.0 if the grid cannot cover the percentile or the pool is empty, and report coverage."
        ),
        "message_sets": (
            "final_message_per_event keeps the message with the smallest time_to_tca in each "
            "event, and the later input row if times tie. random_message_per_event keeps the "
            "first message of each event in a seed-42 permutation of the sorted table. Each "
            "holds exactly one message per event. The decision tolerance comes from all "
            "messages in the table and is reused for both."
        ),
        "tolerance_split": (
            "Fit the tolerance on one random half of event IDs and count flags in the other, "
            "then reverse the roles. This checks sensitivity to the fit sample. The grid and "
            "bands were chosen after archive inspection, and signatures can recur across halves."
        ),
        "sensitivity_ratios": (
            "Descriptive arithmetic, not statistical bounds, estimates or tests. Each ratio "
            "divides the share of atom rows that are flagged or untestable by a detection share "
            "observed on other rows, capped at 1. Unknown reconstructions count as flagged in "
            "the numerator and as undetected in the denominator. The ratio would equal a "
            "sentinel's share of the atom if the sentinel's realized detection share equalled "
            "the denominator, and would bound it if the realized share were at least as large. "
            "Neither condition can be checked. A ratio of 0 records that no atom row was "
            "flagged or untestable. It does not show that no sentinel exists, because a "
            "sentinel confined to rows with implied risk at or below -30 + tolerance is never "
            "flagged. A zero or missing detection share gives null. Pooled ratios weight "
            "strata by atom rows and use 1 where a stratum's ratio is null. No confidence "
            "level attaches to any ratio: messages within an event are dependent, and events "
            "can share signatures."
        ),
        "residual_sensitivity": (
            "An atom with latent risk -30 + s is flagged when its residual exceeds "
            "tolerance - s. The above-floor pools give the proxy share of residuals above "
            "tolerance - s. Reading a ratio as a bound on atoms with latent risk at least "
            "-30 + s needs their realized detection share to be at least the proxy share. "
            "That condition is unobservable and may fail even within the same scaling band."
        ),
        "independent_sentinel_sensitivity": (
            "The denominator is the observed fraction of finite-report rows with implied risk "
            "above -30 + tolerance, overall or within a stratum. A sentinel assigned without "
            "regard to geometry has this detection share in expectation. A sentinel tied to "
            "risk, scaling or other fields may have a lower share."
        ),
        "recording_rule_comparisons": (
            "Flags and near-floor fit compare reported risk to model reconstructions. "
            "A finite report below the atom window conflicts with a universal exact floor. "
            "An exact higher cutoff would leave a gap above -30, so the smallest observed "
            "report above the window constrains its location if other values are unchanged."
        ),
        "maximum_comparison": (
            "Counts compare reported risk to the released maximum. Interpreting an excess "
            "requires that the maximum search included k = 1 and used the same calculation "
            "as the underlying report. Atom rows may reflect reporting transformations."
        ),
    },
    "limits": [
        "The maximum fields and reported risk may share a calculation, so their agreement "
        "checks internal consistency. Geometry also shares release inputs. Adding the "
        "finite-body term to implied risk is a sensitivity check that holds the released "
        "maximum and maximizing scale fixed.",
        "A hard floor and a sentinel applied only to sufficiently small latent risk can "
        "produce identical reports. The release does not identify the producer's rule, "
        "the latent value of an atom or the true collision probability.",
        "Counts and shares describe the released rows. Messages within events are dependent, "
        "and distinct events can share risk and maximum signatures. An event summary or "
        "a single message per event changes the unit being described. The audit assigns no "
        "confidence levels or statistical rejections.",
        "The two release tables overlap. Feature matching can leave ambiguous overlaps and "
        "can remove part of an event. A final row in the subset is the last retained row. "
        "The subset provides overlap sensitivity within the same release.",
        "The release is a curated extract. Rows removed before release cannot be examined.",
    ],
}


def build_report():
    hashes, frames = load_archives()
    recorded = json.loads(ARCHIVE_AUDIT.read_text(encoding="utf-8"))
    tables = {name: audit_archive(frame) for name, frame in frames.items()}
    rest, matched = unmatched_to_train(frames["zenodo_raw"], frames["kelvins_train"])
    tables["zenodo_raw_not_uniquely_matched_to_train"] = audit_messages(rest)[1]
    for name, key in (("zenodo_raw", "raw"), ("kelvins_train", "competition_train")):
        check_counts(tables[name]["counts"], recorded[key])
    raw_event_sizes = frames["zenodo_raw"].groupby("event_id").size()
    retained_event_sizes = (
        rest.groupby("event_id").size().reindex(raw_event_sizes.index, fill_value=0)
    )
    return {
        **NOTES,
        "command": (
            ".venv/r2/Scripts/python.exe ml/src/floor_audit.py "
            "--output experiments/floor_audit.json"
        ),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "seeds": {"random_message_per_event": SEED, "tolerance_split_by_event": SEED},
        "input_sha256": hashes,
        "table_overlap": {
            "source": ARCHIVE_AUDIT.relative_to(ROOT).as_posix(),
            "archive_audit_matched_training_rows": recorded["unique_feature_match"]["matched_rows"],
            "raw_rows_uniquely_matched_to_a_training_row": matched,
            "raw_rows_in_unmatched_subset": len(rest),
            "matching_keys": recorded["unique_feature_match"]["keys"],
            "raw_events_with_rows_removed": int((retained_event_sizes < raw_event_sizes).sum()),
            "raw_events_fully_removed": int((retained_event_sizes == 0).sum()),
        },
        "tables": tables,
    }


def to_json_types(value):
    """Use JSON types, 10 significant digits, and null for undefined numbers."""
    if isinstance(value, dict):
        return {str(key): to_json_types(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_types(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return float(f"{value:.10g}") if np.isfinite(value) else None
    return value


def render(report):
    """Indent objects but keep each list of scalars on one line."""
    text = json.dumps(to_json_types(report), indent=1, allow_nan=False)
    return re.sub(
        r"\[\n\s+([^\[\]{}]*?)\n\s+\]",
        lambda match: "[" + re.sub(r"\n\s+", " ", match[1]) + "]",
        text,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(render(build_report()) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
