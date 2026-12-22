import json

import floor_audit as fa
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize

LN10 = np.log(10)
DATA_PRESENT = (fa.RAW / "zenodo_4463683.zip").exists() and (fa.RAW / "train_data.zip").exists()
# Key fragments that would mark a confidence statement or a test decision. The audit is
# descriptive, so none may appear as a key anywhere in its output.
FORBIDDEN_KEY_PARTS = (
    "confidence", "interval", "p_value", "reject", "status_as", "_limit", "bound", "cap",
)  # fmt: skip


def log10_probability(scale, m2, constant=1e-3):
    """log10 of (C / k) exp(-m^2 / 2k), the model behind the implied-risk formula."""
    return np.log10(constant / scale) - m2 / (2 * scale) / LN10


def maximum_fields(c, k):
    """Released maximum consistent with unscaled risk c at maximising scale k."""
    return c - np.log10(k) - (1 - k) / LN10


def archive(rule, share=0.0, events=3000, per_event=5, seed=7, noise=0.0):
    """Synthetic archive whose maximum fields are consistent with the computed risk c."""
    rng = np.random.default_rng(seed)
    n = events * per_event
    c = rng.uniform(-45, -6, n)
    k = 10 ** rng.uniform(-0.5, 3, n)
    sentinel = rng.random(n) < share
    reported = {
        "hard": np.maximum(-30, c),
        "additive": np.log10(10**c + 1e-30),
        "cutoff": np.where(c < -28, -30.0, c),
        "sentinel": np.where(sentinel, -30.0, c),
        "mixed": np.where(sentinel, -30.0, np.maximum(-30, c)),
        # A sentinel used only where the risk was already below -29.95: never visible.
        "selective": np.where(sentinel & (c < -29.95), -30.0, np.maximum(-30, c)),
    }[rule]
    frame = pd.DataFrame(
        {
            "event_id": np.repeat(np.arange(events), per_event),
            "time_to_tca": np.tile(np.linspace(5, 1, per_event), events),
            "risk": reported,
            "max_risk_estimate": maximum_fields(c, k) + rng.normal(0, noise, n),
            "max_risk_scaling": k,
        }
    )
    return frame, c, sentinel


def audit(frame):
    report = fa.audit_messages(frame)[1]
    return report, report["message_sets"]["all_messages"]["explanations"]


def table_from_implied(risk, implied, scaling):
    """Messages, one per event, with the given reported and implied risk."""
    risk, implied = np.asarray(risk, float), np.asarray(implied, float)
    scaling = np.broadcast_to(np.asarray(scaling, float), risk.shape)
    return fa.prepare(
        pd.DataFrame(
            {
                "event_id": np.arange(len(risk)),
                "time_to_tca": 1.0,
                "risk": risk,
                "max_risk_estimate": maximum_fields(implied, scaling),
                "max_risk_scaling": scaling,
            }
        )
    )


def keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys(item)


# Formula


@pytest.mark.parametrize("m2", [0.5, 2.0, 10.0, 108.0, 500.0])
def test_implied_risk_matches_numerically_maximised_probability(m2):
    result = optimize.minimize_scalar(
        lambda log_k: -log10_probability(np.exp(log_k), m2),
        bounds=(-12, 12),
        method="bounded",
        options={"xatol": 1e-10},
    )
    k_star = float(np.exp(result.x))
    assert k_star == pytest.approx(m2 / 2, rel=1e-4)
    maximum = log10_probability(k_star, m2)
    expected = log10_probability(1.0, m2)
    assert float(fa.implied_risk(maximum, k_star)) == pytest.approx(expected, abs=1e-6)
    # The closed-form maximiser gives the same value exactly.
    exact = log10_probability(m2 / 2, m2)
    assert float(fa.implied_risk(exact, m2 / 2)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("maximum", "scaling"), [(-5, 0), (-5, -2), (np.nan, 3), (-5, np.nan)])
def test_implied_risk_is_undefined_for_invalid_inputs(maximum, scaling):
    assert np.isnan(fa.implied_risk(maximum, scaling))


def test_finite_body_correction_is_the_disc_average():
    for z in (0.5, 3.0, 12.0):
        mean, _ = integrate.quad(lambda r, z=z: 2 * r * np.i0(z * r), 0, 1)
        assert float(fa.finite_body_log10(z)) == pytest.approx(
            np.log10(mean * np.exp(-z)) + z / LN10
        )
    assert float(fa.finite_body_log10(0.0)) == 0.0


def test_scaling_bands_are_half_open_and_invalid_values_are_labelled():
    values = [0.5, 1, 9.99, 10, 53.99, 54, 1e9, np.nan, 0, -1]
    assert list(fa.scaling_band(values)) == [
        "0 to 1", "1 to 10", "1 to 10", "10 to 54", "10 to 54", "54 and above",
        "54 and above", "invalid", "invalid", "invalid",
    ]  # fmt: skip


def geometry_row(**changes):
    row = {
        **{f"relative_position_{a}": v for a, v in zip("rtn", (250.0, 40.0, 100.0), strict=True)},
        **{f"relative_velocity_{a}": v for a, v in zip("rtn", (0.0, 100.0, 0.0), strict=True)},
        **{f"t_sigma_{a}": v for a, v in zip("rtn", (40.0, 300.0, 25.0), strict=True)},
        **{f"c_sigma_{a}": v for a, v in zip("rtn", (30.0, 200.0, 15.0), strict=True)},
        **{f"{s}_{name}": 0.0 for s in "tc" for name in ("ct_r", "cn_r", "cn_t")},
        "t_span": 4.0,
        "c_span": 2.0,
        "t_j2k_sma": 7000.0,
        "c_j2k_sma": 7000.0,
    }
    return {**row, **changes}


def test_geometry_matches_the_closed_form_and_the_disc_integral():
    # Velocity along T keeps both frames aligned, so the encounter plane is R-N and the
    # combined covariance is diagonal with the summed variances.
    result = fa.geometry_risk(pd.DataFrame([geometry_row()]))
    variance = np.array([40.0**2 + 30.0**2, 25.0**2 + 15.0**2])
    miss = np.array([250.0, 100.0])
    radius = (4.0 + 2.0) / 2
    m2 = float(np.sum(miss**2 / variance))
    point = np.log10(radius**2 / 2) - np.log10(variance.prod()) / 2 - m2 / 2 / LN10
    assert result.loc[0, "geometry_failure"] == "none"
    assert result.loc[0, "half_m2"] == pytest.approx(m2 / 2, rel=1e-12)
    assert result.loc[0, "geometry"] == pytest.approx(point, abs=1e-12)

    def density(r, theta):
        u = miss + r * np.array([np.cos(theta), np.sin(theta)])
        return np.exp(-0.5 * np.sum(u**2 / variance)) / (2 * np.pi * np.sqrt(variance.prod()))

    exact, _ = integrate.dblquad(
        lambda r, theta: r * density(r, theta), 0, 2 * np.pi, 0, radius, epsabs=0, epsrel=1e-10
    )
    plain = np.log10(exact) - point
    corrected = np.log10(exact) - (point + result.loc[0, "finite_body"])
    # The gradient term dominates here, so the first-order correction removes most of the
    # error. What is left is the curvature the correction ignores.
    assert result.loc[0, "finite_body"] > 0
    assert abs(corrected) < 0.25 * abs(plain)


def test_geometry_failures_are_labelled_not_dropped():
    frame = pd.DataFrame(
        [geometry_row(), geometry_row(c_sigma_t=np.nan), geometry_row(t_span=-10.0)]
    )
    result = fa.geometry_risk(frame)
    assert list(result["geometry_failure"]) == ["none", "non_finite", "non_positive_radius"]
    assert np.isfinite(result.loc[0, "geometry"])
    assert result["geometry"].iloc[1:].isna().all()


# Input checks


def test_prepare_rejects_missing_columns_and_missing_event_keys():
    frame, _, _ = archive("hard", events=3)
    with pytest.raises(ValueError, match="missing required columns"):
        fa.prepare(frame.drop(columns="max_risk_scaling"))
    with pytest.raises(ValueError, match="event ID"):
        fa.prepare(frame.assign(time_to_tca=np.nan))


def test_prepare_orders_messages_and_keeps_the_input_row():
    frame = pd.DataFrame(
        {
            "event_id": [2, 1, 2, 1, 2],
            "time_to_tca": [1.0, 4.0, 3.0, 2.0, 2.0],
            "risk": [-10.0, -30.0, -12.0, -11.0, -30.0],
            "max_risk_estimate": [-9.0] * 5,
            "max_risk_scaling": [1.0] * 5,
        },
        index=[10, 11, 12, 13, 14],
    )
    table = fa.prepare(frame)
    assert list(table["row"]) == [1, 3, 2, 4, 0]
    assert list(table["final"]) == [False, True, False, False, True]
    assert list(table["atom"]) == [True, False, False, True, False]
    assert table.loc[table["final"], "time_to_tca"].tolist() == [2.0, 1.0]


def test_invalid_risk_and_missing_maximum_stay_in_the_counts():
    frame, _, _ = archive("hard", events=4)
    frame.loc[0, "risk"] = np.nan
    frame.loc[1, "max_risk_scaling"] = np.nan
    table = fa.prepare(frame)
    assert int((~np.isfinite(table["risk"])).sum()) == 1
    assert int(table["implied"].isna().sum()) == 1
    assert (table["k_band"] == "invalid").sum() == 1
    assert len(table) == len(frame)
    assert (
        not (table["atom"] | table["non_atom"] | table["below"])
        .iloc[np.flatnonzero(table["row"] == 0)]
        .any()
    )


# Each recording rule leaves its own signature in the descriptive counts


def test_hard_lower_bound_leaves_no_atom_above_minus30_and_no_gap():
    frame, c, _ = archive("hard")
    report, result = audit(frame)
    assert report["counts"]["below_minus30_rows"] == 0
    assert report["atom_rows_implied_above_minus30"]["rows"] == []
    assert result["independent_sentinel_sensitivity"]["flagged_atoms"] == 0
    closer = result["closer_to_hard_than_additive_within_1_of_minus30"]
    assert closer["of"] > 0 and closer["count"] == closer["of"]
    edge = -30 + np.log10(np.expm1(LN10 * 1e-6))
    assert result["atom_rows_where_additive_floor_would_show"] == int(
        ((c <= -30) & (c > edge)).sum()
    )
    assert result["atom_share_implied_within_0.5_above_tolerance"]["share"] == 0.0
    assert report["reports_above_minus30"]["largest_spacing_from_minus30_to_minus28"] < 0.1
    assert report["dependence"]["events_with_atom_contradiction"]["0.1"]["count"] == 0


def test_additive_floor_bends_reports_upward_above_minus30():
    frame, _, _ = archive("additive")
    report, result = audit(frame)
    assert result["atom_rows_where_additive_floor_would_show"] == 0
    closer = result["closer_to_hard_than_additive_within_1_of_minus30"]
    assert closer["of"] > 0 and closer["count"] == 0
    bands = report["implied_bands"]
    row = next(r for r in bands["rows"] if r[0] == -30.1)
    assert row[3] == 0 and row[4] > 0
    # Reported minus implied is log10(1 + 10^(-30 - c)), about 0.33 in the middle of the bin.
    assert row[5] == pytest.approx(np.log10(1 + 10**0.05), abs=0.02)


def test_higher_cutoff_puts_atoms_above_minus30_and_leaves_a_gap():
    frame, c, _ = archive("cutoff")
    report, result = audit(frame)
    tolerance = result["tolerance"]
    rows = report["atom_rows_implied_above_minus30"]["rows"]
    assert len(rows) == int(((c > -30 + 1e-9) & (c < -28)).sum())
    flagged = result["independent_sentinel_sensitivity"]["flagged_atoms"]
    assert flagged == int(((c > -30 + tolerance) & (c < -28)).sum())
    assert result["atom_share_implied_within_0.5_above_tolerance"]["share"] == 1.0
    assert result["smallest_above_floor_report"] >= -28
    above = report["reports_above_minus30"]
    assert sum(above["counts_per_0.1_from_minus30_to_minus28"]) == 0
    assert above["largest_spacing_from_minus30_to_minus28"] == 2.0


def test_pure_sentinel_leaves_reports_below_minus30_and_resembles_the_table():
    frame, c, sentinel = archive("sentinel", share=0.4)
    report, result = audit(frame)
    assert report["counts"]["below_minus30_rows"] == int((~sentinel & (c < -30 - 1e-6)).sum())
    assert result["rows_reported_below_minus30"] > 0
    sensitivity = result["independent_sentinel_sensitivity"]
    tolerance = result["tolerance"]
    assert sensitivity["flagged_atoms"] == int((sentinel & (c > -30 + tolerance)).sum())
    # Every atom is a sentinel drawn without regard to geometry, so its detection share is
    # close to the table's and the ratio is close to 1.
    assert sensitivity["ratio_to_baseline_detection_share"] >= 0.95


@pytest.mark.parametrize("share", [0.05, 0.2])
def test_mixed_case_ratio_tracks_the_known_sentinel_share(share):
    frame, c, sentinel = archive("mixed", share=share, events=4000)
    report, result = audit(frame)
    atoms = (frame["risk"] == -30).to_numpy()
    truth = sentinel.sum() / atoms.sum()
    tolerance = result["tolerance"]
    sensitivity = result["independent_sentinel_sensitivity"]
    assert sensitivity["atoms"] == atoms.sum()
    assert sensitivity["flagged_atoms"] == int((sentinel & (c > -30 + tolerance)).sum())
    assert sensitivity["flagged_or_untestable_share"] == pytest.approx(
        sensitivity["flagged_atoms"] / atoms.sum()
    )
    # The sentinel ignores geometry here, which is the scenario the ratio describes.
    assert sensitivity["ratio_to_baseline_detection_share"] == pytest.approx(truth, rel=0.1)
    # Reconstruction is exact, so every atom with latent risk at least -30 + s > tolerance is
    # flagged and the proxy share is 1. The ratio then covers the violating share.
    residual = report["residual_sensitivity"]["above_floor_in_atom_bands"]
    for shift, _, proxy, ratio in residual["values"]:
        assert proxy == 1.0
        assert ratio == pytest.approx(sensitivity["flagged_or_untestable_share"])
        assert (sentinel & (c >= -30 + shift)).sum() / atoms.sum() <= ratio


def test_residual_ratio_covers_violations_with_noisy_reconstruction():
    frame, c, sentinel = archive("mixed", share=0.1, events=4000, noise=0.05)
    report, _ = audit(frame)
    atoms = (frame["risk"] == -30).to_numpy()
    residual = report["residual_sensitivity"]["above_floor_in_atom_bands"]
    values = {row[0]: row for row in residual["values"]}
    # The noise makes the proxy share informative at the smallest shift.
    assert 0 < values[0.5][2] < 1
    for shift in (1.0, 2.0, 5.0):
        assert (sentinel & (c >= -30 + shift)).sum() / atoms.sum() <= values[shift][3]


def test_selective_sentinel_gives_zero_ratio_although_present():
    """A zero ratio is arithmetic. It does not show that no sentinel exists."""
    frame, c, sentinel = archive("selective", share=0.5)
    report, result = audit(frame)
    assert result["tolerance"] == 0.1
    hidden = int((sentinel & (c > -30) & (c < -29.95)).sum())
    assert hidden > 0
    assert result["independent_sentinel_sensitivity"]["ratio_to_baseline_detection_share"] == 0
    assert report["residual_sensitivity"]["flagged_or_untestable_share"] == 0
    # Confined to risks already below -30, a sentinel leaves the same table as a hard bound.
    hard, _, _ = archive("hard")
    negligible = hard.assign(risk=np.where(sentinel & (c < -30), -30.0, hard["risk"]))
    assert fa.render(fa.audit_messages(negligible)[1]) == fa.render(fa.audit_messages(hard)[1])


# Tolerance


def test_decision_tolerance_comes_from_the_atom_bands_and_is_split_by_events():
    frame, _, _ = archive("hard", events=800)
    noise = np.random.default_rng(1).normal(0, 0.02, len(frame))
    frame["max_risk_estimate"] += noise
    table = fa.prepare(frame)
    chosen = fa.decision_tolerance(table)
    assert chosen["tolerance"] == 0.1
    assert chosen["covers_empirical_quantile"] is True
    assert chosen["non_atom_rows_used"] == int(table["non_atom"].sum())
    split = fa.tolerance_split(table)
    assert set(split) == {"first_to_second", "second_to_first"}
    held = [value["held_out_atoms"] for value in split.values()]
    assert sum(held) == int(table["atom"].sum())
    events = [value["held_out_events"] for value in split.values()]
    assert sum(events) == table["event_id"].nunique()
    assert all(value["tolerance"] == 0.1 for value in split.values())
    assert fa.tolerance_split(table) == split


def test_atoms_in_a_band_restrict_the_tolerance_population():
    frame = pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4],
            "time_to_tca": [1.0] * 4,
            "risk": [-30.0, -10.0, -10.0, -10.0],
            "max_risk_estimate": [-6.0, -6.0, -6.0, -6.0],
            "max_risk_scaling": [100.0, 100.0, 2.0, 2.0],
        }
    )
    table = fa.prepare(frame)
    table.loc[table["event_id"] == 3, "error"] = 5.0
    chosen = fa.decision_tolerance(table)
    assert chosen["scaling_bands_used"] == ["54 and above"]
    assert chosen["non_atom_rows_used"] == 1
    assert chosen["error_quantile_0.999_all_non_atom"] > chosen["error_quantile_0.999"]


def test_tolerance_reports_when_the_grid_cannot_cover_the_quantile():
    table = table_from_implied([-30.0, -10.0, -10.0], [-40.0, -8.0, -8.0], 100.0)
    chosen = fa.decision_tolerance(table)
    assert chosen["error_quantile_0.999"] == pytest.approx(2.0)
    assert chosen["tolerance"] == 1.0
    assert chosen["covers_empirical_quantile"] is False
    fallback = fa.decision_tolerance(table_from_implied([-10.0, -10.0], [-10.05, -9.95], 1.0))
    assert fallback["used_all_above_floor_as_fallback"] is True
    assert fallback["tolerance"] == 0.1


# Sensitivity ratios are arithmetic on observed shares


def test_sentinel_ratio_divides_the_flagged_share_by_the_table_share():
    rng = np.random.default_rng(3)
    implied = rng.uniform(-45, -6, 20000)
    atom = np.ones(len(implied), dtype=bool)
    result = fa.sentinel_sensitivity(atom, implied, 0.1)
    detected = float(np.mean(implied > -29.9))
    assert result["baseline_detection"]["share"] == pytest.approx(detected)
    assert result["flagged_atoms"] == int((implied > -29.9).sum())
    assert result["flagged_or_untestable_share"] == pytest.approx(detected)
    assert result["ratio_to_baseline_detection_share"] == pytest.approx(1.0)
    clean = fa.sentinel_sensitivity(atom, np.minimum(implied, -31), 0.1)
    assert clean["flagged_atoms"] == 0
    assert clean["baseline_detection"]["share"] == 0.0
    assert clean["ratio_to_baseline_detection_share"] is None


def test_untestable_atoms_count_as_flagged_and_as_undetected_in_the_baseline():
    implied = np.array([np.nan] * 5 + [-40.0] * 95 + [-20.0] * 900)
    atom = np.arange(1000) < 100
    result = fa.sentinel_sensitivity(atom, implied, 0.1)
    assert result["untestable_atoms"] == 5
    assert result["flagged_atoms"] == 0
    assert result["untestable_baseline_rows"] == 5
    assert result["baseline_detection"] == {"count": 900, "of": 1000, "share": 0.9}
    assert result["flagged_or_untestable_share"] == pytest.approx(0.05)
    assert result["ratio_to_baseline_detection_share"] == pytest.approx(0.05 / 0.9)
    none_flagged = fa.sentinel_sensitivity(atom, np.where(np.isnan(implied), -40, implied), 0.1)
    assert none_flagged["ratio_to_baseline_detection_share"] == 0.0


def test_stratified_ratio_weights_strata_and_uses_one_where_undefined():
    first = (
        [-30.0] * 4 + [-10.0] * 4,
        [-40.0, -40.0, -40.0, -20.0, -20.0, -20.0, -20.0, -40.0],
        1.0,
    )
    second = ([-30.0, -30.0, -10.0], [-40.0, -40.0, -40.0], 100.0)
    third = ([-10.0, -10.0], [-20.0, -20.0], 0.5)
    parts = (first, second, third)
    risk = np.concatenate([part[0] for part in parts])
    implied = np.concatenate([part[1] for part in parts])
    scaling = np.concatenate([np.full(len(part[0]), part[2]) for part in parts])
    table = table_from_implied(risk, implied, scaling)
    result = fa.stratified_sentinel(table, "k_band", 0.1)
    rows = {row[0]: dict(zip(result["columns"], row, strict=True)) for row in result["rows"]}
    assert set(rows) == {"1 to 10", "54 and above"}
    assert rows["1 to 10"]["baseline_detection_share"] == 0.5
    assert rows["1 to 10"]["ratio_to_baseline_detection_share"] == 0.5
    assert rows["54 and above"]["ratio_to_baseline_detection_share"] is None
    assert result["pooled_ratio_to_baseline_detection_share"] == pytest.approx((0.5 * 4 + 2) / 6)


def test_residual_ratio_uses_each_proxy_pool():
    risk = [-30.0] * 4 + [-26.0, -20.0, -20.0, -20.0]
    implied = [-40.0, -40.0, -40.0, -29.5, -27.0, -20.3, -20.0, -19.95]
    result = fa.residual_sensitivity(table_from_implied(risk, implied, 100.0), 0.1)
    assert result["flagged_or_untestable_share"] == 0.25
    values = {row[0]: row for row in result["above_floor_in_atom_bands"]["values"]}
    assert values[0.5][1:] == [3, 0.75, pytest.approx(1 / 3)]
    assert values[2.0][1:] == [4, 1.0, 0.25]
    deep = result["above_floor_in_atom_bands_reported_at_most_-25"]
    assert deep["rows"] == 1
    deep_values = {row[0]: row for row in deep["values"]}
    assert deep_values[0.5][1:] == [0, 0.0, None]
    assert deep_values[2.0][1:] == [1, 1.0, 0.25]


def test_output_has_no_confidence_or_test_keys():
    frame, _, _ = archive("mixed", share=0.1, events=300)
    report = fa.audit_messages(frame)[1]
    found = {key for key in keys(report) for part in FORBIDDEN_KEY_PARTS if part in key}
    assert not found
    assert not {key for key in keys(fa.NOTES) for part in FORBIDDEN_KEY_PARTS if part in key}


# Dependence and message sets


def test_one_message_per_event_sets_are_final_and_seeded_random():
    frame, _, _ = archive("mixed", share=0.1, events=400)
    table = fa.prepare(frame.sample(frac=1, random_state=0))
    sets = fa.message_sets(table)
    events = table["event_id"].nunique()
    assert len(sets["all_messages"]) == len(table)
    for name in ("final_message_per_event", "random_message_per_event"):
        part = sets[name]
        assert len(part) == events and part["event_id"].is_unique
    final = sets["final_message_per_event"]
    smallest = table.groupby("event_id")["time_to_tca"].min()
    assert (final.set_index("event_id")["time_to_tca"] == smallest).all()
    random = sets["random_message_per_event"]
    again = fa.message_sets(table)["random_message_per_event"]
    assert random.index.equals(again.index)
    # With five messages per event, about one draw in five is the final message.
    assert 0.1 < random["final"].mean() < 0.3
    report = fa.audit_messages(frame)[1]["message_sets"]
    assert report["final_message_per_event"]["messages"] == events
    assert report["random_message_per_event"]["messages"] == events


def test_event_level_dependence_counts_events_not_messages():
    frame, _, _ = archive("cutoff", events=500)
    frame.loc[frame.index[frame["risk"] == -30][:2], "max_risk_scaling"] = np.nan
    table = fa.prepare(frame)
    result = fa.dependence(table)
    counted = result["events_with_atom_contradiction"]["0.1"]
    atoms = table[table["atom"]]
    expected = atoms.loc[atoms["implied"] > -29.9, "event_id"].nunique()
    assert counted["count"] == expected
    assert counted["of"] == result["events_with_atom"] == atoms["event_id"].nunique()
    missing = atoms.loc[atoms["implied"].isna(), "event_id"].nunique()
    assert result["events_with_atom_without_implied"] == missing >= 1


# Archive-level pieces


def test_reported_above_maximum_is_counted_by_band_and_tolerance():
    frame = pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4, 5],
            "time_to_tca": [1.0] * 5,
            "risk": [-6.0, -7.0, -8.0, -30.0, -9.0],
            "max_risk_estimate": [-6.5, -7.05, -8.0, -4.0, -9.0],
            "max_risk_scaling": [0.5, 3.0, 20.0, 80.0, 80.0],
        }
    )
    result = fa.maximum_contradictions(fa.prepare(frame))
    by_tolerance = result["reported_above_maximum_by_tolerance"]
    assert by_tolerance["0.0"]["non_atom"]["count"] == 2
    assert by_tolerance["0.1"]["non_atom"]["count"] == 1
    assert by_tolerance["0.5"]["non_atom"]["count"] == 0
    assert result["non_atom_reported_above_maximum_by_scaling_band"]["0 to 1"]["count"] == 1
    assert result["non_atom_reported_above_maximum_by_scaling_band"]["54 and above"]["count"] == 0
    assert result["largest_excess"]["non_atom"] == pytest.approx(0.5)
    assert result["atom_rows_with_maximum_below_minus30"] == 0
    assert (
        fa.maximum_contradictions(fa.prepare(frame.assign(max_risk_estimate=-31.0)))[
            "atom_rows_with_maximum_below_minus30"
        ]
        == 1
    )


def test_atom_maximum_range_and_edges_use_the_scaling_bands():
    frame = pd.DataFrame(
        {
            "event_id": range(6),
            "time_to_tca": [1.0] * 6,
            "risk": [-30.0, -30.0, -12.0, -12.0, -12.0, -29.95],
            "max_risk_estimate": [-8.0, -5.0, -7.0, -7.0, -7.0, -7.0],
            "max_risk_scaling": [54.0, 300.0, 53.0, 56.0, 9.0, 56.0],
        }
    )
    table = fa.prepare(frame)
    result = fa.atom_maximum_range(table)
    assert result["smallest_scaling_on_atom"] == 54.0
    assert result["atom"]["max_risk_estimate"]["minimum"] == -8.0
    assert result["atom"]["max_risk_estimate"]["maximum"] == -5.0
    assert result["scaling_band_counts"]["54 and above"] == {"atom": 2, "non_atom": 2}
    share = result["atom_share_of_finite_risk_rows_with_scaling_at_least_atom_minimum"]
    assert (share["count"], share["of"]) == (2, 4)
    edges = fa.near_edges(table)
    window = edges["scaling_within_5%_of_band_edge"]
    assert window["54"] == {"atom": 1, "non_atom": 3}
    assert edges["non_atom_reported_above_minus30_by_at_most"]["0.1"] == 1


def test_transitions_count_entries_exits_and_unchanged_fields():
    frame = pd.DataFrame(
        {
            "event_id": [1, 1, 1, 1, 2],
            "time_to_tca": [4.0, 3.0, 2.0, 1.0, 1.0],
            "risk": [-20.0, -30.0, -30.0, -21.0, -30.0],
            "max_risk_estimate": [-10.0, -10.0, -10.0, -11.0, -10.0],
            "max_risk_scaling": [2.0, 2.0, 2.0, 2.0, 2.0],
        }
    )
    result = fa.transitions(fa.prepare(frame))
    assert result["pairs"] == 3
    assert result["into_atom"]["pairs"] == 1
    assert result["stay_atom"]["pairs"] == 1
    assert result["out_of_atom"]["pairs"] == 1
    assert result["into_atom"]["identical_maximum_fields"] == 1
    assert result["out_of_atom"]["identical_maximum_fields"] == 0


def test_missingness_groups_columns_missing_together():
    frame, _, _ = archive("hard", events=20)
    frame["a"] = np.where(frame["risk"] == -30, np.nan, 1.0)
    frame["b"] = frame["a"]
    frame["c"] = 1.0
    table = fa.prepare(frame)
    groups = fa.missingness(table, frame.columns)
    assert len(groups) == 1
    assert groups[0]["columns"] == ["a", "b"]
    assert groups[0]["atom_share"] == 1.0
    assert groups[0]["non_atom_missing"] == 0


def test_unmatched_subset_removes_only_uniquely_matched_rows():
    keys = {"time_to_tca": [1.0, 2.0, 3.0, 3.0], "mission_id": [1] * 4}
    raw = pd.DataFrame(
        {**keys, "miss_distance": [10.0, 20.0, 30.0, 30.0], "relative_speed": [5.0] * 4,
         "event_id": [1, 2, 3, 4]}
    )  # fmt: skip
    train = raw.iloc[[0, 2]].reset_index(drop=True)
    rest, matched = fa.unmatched_to_train(raw, train)
    assert matched == 1  # rows 2 and 3 repeat their features and cannot be matched
    assert list(rest["event_id"]) == [2, 3, 4]


def test_check_counts_stops_on_any_difference():
    recorded = {
        "rows": 3, "events": 2, "minus30_rows": 1, "below_minus30_rows": 0,
        "missing_risk_rows": 0,
    }  # fmt: skip
    counts = {
        "rows": 3, "events": 2, "atom_rows": 1, "below_minus30_rows": 0, "invalid_risk_rows": 0,
    }  # fmt: skip
    fa.check_counts(counts, recorded)
    with pytest.raises(ValueError, match="atom_rows"):
        fa.check_counts({**counts, "atom_rows": 2}, recorded)


def test_render_is_deterministic_and_uses_null_for_undefined_numbers():
    frame, _, _ = archive("mixed", share=0.1, events=300)
    first = fa.render(fa.audit_messages(frame)[1])
    second = fa.render(fa.audit_messages(frame.copy())[1])
    assert first == second
    assert json.loads(first)["counts"]["rows"] == len(frame)
    assert fa.render({"x": [1.0, float("nan")], "y": np.float64("inf")}) == (
        '{\n "x": [1.0, null],\n "y": null\n}'
    )


# Saved report. It is tracked, so these checks run without the raw archives.


@pytest.fixture(scope="module")
def saved():
    return json.loads(fa.OUTPUT.read_text(encoding="utf-8"))


def test_saved_report_counts_match_the_archive_audit(saved):
    recorded = json.loads(fa.ARCHIVE_AUDIT.read_text(encoding="utf-8"))
    for name, key in (("zenodo_raw", "raw"), ("kelvins_train", "competition_train")):
        counts = saved["tables"][name]["counts"]
        assert counts["rows"] == recorded[key]["rows"]
        assert counts["events"] == recorded[key]["events"]
        assert counts["atom_rows"] == recorded[key]["minus30_rows"]
        assert counts["below_minus30_rows"] == recorded[key]["below_minus30_rows"]
        assert counts["invalid_risk_rows"] == recorded[key]["missing_risk_rows"]
    overlap = saved["table_overlap"]
    assert (
        overlap["raw_rows_uniquely_matched_to_a_training_row"]
        == overlap["archive_audit_matched_training_rows"]
        == recorded["unique_feature_match"]["matched_rows"]
    )
    raw = saved["tables"]["zenodo_raw"]["counts"]
    rest = saved["tables"]["zenodo_raw_not_uniquely_matched_to_train"]["counts"]
    assert rest["rows"] == overlap["raw_rows_in_unmatched_subset"]
    assert rest["rows"] + overlap["raw_rows_uniquely_matched_to_a_training_row"] == raw["rows"]
    assert raw["events"] - rest["events"] == overlap["raw_events_fully_removed"]


def test_saved_report_is_descriptive_and_internally_consistent(saved):
    assert not {key for key in keys(saved) for part in FORBIDDEN_KEY_PARTS if part in key}
    assert saved["seeds"] == {"random_message_per_event": 42, "tolerance_split_by_event": 42}
    for table in saved["tables"].values():
        counts, sets = table["counts"], table["message_sets"]
        assert (
            counts["atom_rows"]
            + counts["non_atom_rows"]
            + counts["below_minus30_rows"]
            + (counts["invalid_risk_rows"])
            == counts["rows"]
        )
        assert sets["all_messages"]["messages"] == counts["rows"]
        for name in ("final_message_per_event", "random_message_per_event"):
            assert sets[name]["messages"] == counts["events"]
        final_atoms = sets["final_message_per_event"]["explanations"][
            "independent_sentinel_sensitivity"
        ]["atoms"]
        assert final_atoms == counts["atom_final_messages"]
        for part in sets.values():
            sensitivity = part["explanations"]["independent_sentinel_sensitivity"]
            share = sensitivity["flagged_or_untestable_share"]
            assert share == pytest.approx(
                (sensitivity["flagged_atoms"] + sensitivity["untestable_atoms"])
                / sensitivity["atoms"]
            )
            if sensitivity["baseline_detection"]["share"]:
                assert sensitivity["ratio_to_baseline_detection_share"] == pytest.approx(
                    min(1.0, share / sensitivity["baseline_detection"]["share"]), rel=1e-9
                )


# Released archives


@pytest.fixture(scope="module")
def released():
    if not DATA_PRESENT:
        pytest.skip("raw archives are not downloaded")
    return fa.build_report()


def release_pins():
    path = fa.ROOT / "experiments/release-requirements.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    pairs = (line.split("==") for line in lines if "==" in line and not line.startswith("#"))
    return {name.strip().lower(): version.strip() for name, version in pairs}


def test_saved_report_records_the_active_release_pins():
    # The saved report was generated under experiments/release-requirements.txt (.venv/r2).
    # Its version stamp must name those pins, not the historical FMTS runtime.
    saved = json.loads(fa.OUTPUT.read_text(encoding="utf-8"))
    pins = release_pins()
    assert saved["versions"] == {name: pins[name] for name in saved["versions"]}


@pytest.mark.skipif(not DATA_PRESENT, reason="raw archives are not downloaded")
def test_released_report_reproduces_byte_for_byte_and_matches_the_saved_file(released):
    text = fa.render(released) + "\n"
    assert fa.render(fa.build_report()) + "\n" == text
    saved = fa.OUTPUT.read_text(encoding="utf-8")
    if released["versions"] == json.loads(saved)["versions"]:
        # Pinned runtime (CI, .venv/r2): the whole file, version stamp included.
        assert saved == text
    else:
        # Another runtime (e.g. the historical numpy==2.4.0 .venv) can only differ in the
        # version stamp. Every other byte must still match; the stamp itself is checked
        # against the release pins above, and the full comparison runs in the pinned env.
        stamped = {**released, "versions": json.loads(saved)["versions"]}
        assert saved == fa.render(stamped) + "\n"
