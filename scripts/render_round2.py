"""Render the floor audit, selector and refit reports as LaTeX macros, tables and two figures.

Reads experiments/floor_audit.json, selector.json, refit_windows.json, refit_linux.json and
fit_sensitivity.json.
Nothing is refitted, resampled or drawn at random here, so equal inputs give equal outputs. The
digest covers only the parts that are rendered, so refreshed run metadata does not change it.
The Linux counts are recomputed from the per-archive records and checked against the report's
totals. They describe the frozen FMTS refit only, not the selector fit or the offline replay.
The sensitivity counts are recomputed from the per-run records in the same way.
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from render_audits import GRID, INK, MUTED, ROOT, STYLE, digest, load, number, percent

FLOOR = ROOT / "experiments/floor_audit.json"
SELECTOR = ROOT / "experiments/selector.json"
REFIT = ROOT / "experiments/refit_windows.json"
LINUX = ROOT / "experiments/refit_linux.json"
SENSITIVITY = ROOT / "experiments/fit_sensitivity.json"
TEX = ROOT / "paper/round2_results.tex"
FLOOR_FIGURE = ROOT / "docs/figures/round2-floor.png"
SELECTOR_FIGURE = ROOT / "docs/figures/round2-selector.png"

TABLES = {
    "zenodo_raw": "Raw release",
    "kelvins_train": "Challenge training",
    "zenodo_raw_not_uniquely_matched_to_train": "Raw, not matched",
}
MESSAGE_SETS = {
    "all_messages": "All",
    "final_message_per_event": "Final",
    "random_message_per_event": "Random",
}
BAND_SETS = {"all_messages": "all_messages", "final_message_per_event": "final_messages"}
BANDS = ("0 to 1", "1 to 10", "10 to 54", "54 and above")
POLICIES = {
    "persistence": "Persistence",
    "guarded": "Guarded",
    "direct": "Direct",
    "safeguarded_direct": "Safeguarded direct",
    "last_atom_rule": "Last-report rule",
    "global_selection": "Global selection",
    "constant_blend": "Constant blend",
    "last_atom_selector": "Last-report selector",
    "scaling_selector": "Scaling selector",
    "hard_selector": "Hard selector",
    "plug_in_selector": "Plug-in selector",
    "propensity_blend": "Propensity blend",
}
ABLATIONS = {
    "uncalibrated_probability": "Uncalibrated probability",
    "shuffled_probability": "Shuffled probability",
    "true_atom_label": "True label (not deployable)",
}
FLUX = {"low_to_high": "F10 low to high", "high_to_low": "F10 high to low"}
METRICS = ("mae", "atom_mae", "non_atom_mae")
BLUE, ORANGE = "#257de0", "#f47230"
DATASETS = {"esa": "ESA", "sim": "Simulation"}
OFFICIAL = "esa_seed42_official_predictions.npz"
HURDLE = "/models/decision_hurdle"
SEED_GROUPS = {"seeds_42_51": "Seeds 42--51", "seeds_1042_1051": "Seeds 1042--1051"}
THREADS = "threads_seed42"
# Seeds the text discusses beside the reviewer-probed ones: the other fit below persistence.
SELECTED_SEEDS = (47, 1042, 1043, 1044)


def pick(source, names):
    return {name: source[name] for name in names}


def floor_inputs(report):
    """Counts and shares only. The report assigns no confidence levels, so none are rendered."""
    tables = {}
    for name in TABLES:
        source = report["tables"][name]
        tables[name] = {
            "counts": source["counts"],
            "tolerance": source["decision_tolerance"]["tolerance"],
            "sets": {
                key: source["message_sets"][key]["contradictions"]["by_tolerance"]
                for key in MESSAGE_SETS
            },
            "band_detection": {
                key: detection_within_band(source["sentinel_by_scaling_band"][short])
                for key, short in BAND_SETS.items()
            },
            "closer": {
                key: source["message_sets"][key]["explanations"][
                    "closer_to_hard_than_additive_within_1_of_minus30"
                ]
                for key in MESSAGE_SETS
            },
        }
    raw = report["tables"]["zenodo_raw"]
    evidence = raw["message_sets"]["all_messages"]["explanations"]
    tables["zenodo_raw"] |= {
        "atom_above": raw["atom_rows_implied_above_minus30"]["rows"],
        "maximum": pick(
            raw["maximum_contradictions"], ("reported_above_maximum_by_tolerance", "largest_excess")
        ),
        "scaling": pick(
            raw["atom_maximum_range"], ("smallest_scaling_on_atom", "scaling_band_counts")
        ),
        "band": band_composition(raw["sentinel_by_scaling_band"]["all_messages"]),
        "residual": residual_scenarios(raw["residual_sensitivity"]),
        "smallest_report": evidence["smallest_above_floor_report"],
        "just_above": evidence["atom_share_implied_within_0.5_above_tolerance"],
        "implied_bands": raw["implied_bands"],
        "reconstruction": pick(
            raw["reconstruction"],
            ("implied", "by_scaling_band", "implied_if_factor_scaled_sigma", "geometry"),
        ),
        "secondary": raw["secondary_contradictions"],
        "exceptions": pick(
            raw["non_atom_implied_at_most_minus30"],
            ("messages", "events", "relative_speed_below_1000_m_s", "finite_body"),
        ),
    }
    return {
        "matched": report["table_overlap"]["raw_rows_uniquely_matched_to_a_training_row"],
        "tables": tables,
    }


def band_composition(part):
    """Rows of the scaling band that holds every atom row, split into atom and non-atom rows.

    No atom row is implied above the tolerance (checked in the tests), so every detection in the
    band's share comes from its non-atom rows. The count is recovered from the stored share.
    """
    row = dict(zip(part["columns"], part["rows"][0], strict=True))
    detected = row["baseline_detection_share"] * row["finite_report_rows"]
    if abs(detected - round(detected)) > 1e-6 or row["flagged_atoms"] or row["untestable_atoms"]:
        raise ValueError("the band's detections are not all non-atom rows")
    return {
        "rows": row["finite_report_rows"],
        "atoms": row["atoms"],
        "non_atom_detected": round(detected),
    }


def residual_scenarios(part):
    """Share of non-atom errors in the atom's band that would flag an atom s above -30."""
    pool = part["above_floor_in_atom_bands"]
    rows = [dict(zip(pool["columns"], row, strict=True)) for row in pool["values"]]
    return {
        "rows": pool["rows"],
        "shares": {f"{row['shift']:g}": row["proxy_detection_share"] for row in rows},
    }


def detection_within_band(part):
    """Share implied above the tolerance in the scaling band that holds every atom row."""
    row = dict(zip(part["columns"], part["rows"][0], strict=True))
    if len(part["rows"]) != 1 or row["k_band"] != BANDS[-1]:
        raise ValueError("the atom no longer lies in one scaling band")
    return row["baseline_detection_share"]


def selector_inputs(report):
    ablation = report["implied_risk_ablation"]
    return {
        "pooled": report["id_blocks"]["pooled"],
        "shuffle": report["id_blocks"]["pooled_shuffle"],
        "order": id_order(report["id_blocks"]["event_id_order"]),
        "runs": selector_runs(report),
        "implied": {
            "id_blocks": ablation["id_blocks"]["with_minus_without"],
            "decision": ablation["id_blocks"]["pooled_with_implied_risk"]["decision"],
            **ablation["flux_blocks_with_minus_without"],
        },
    }


def id_order(part):
    """Rank correlations only. The report's permutation references are not rendered."""
    return {
        "events": part["events"],
        "consecutive": part["consecutive_id_pairs"],
        "variables": {
            name: {
                "missing": entry["missing"],
                "trend": entry["spearman_with_id"]["rho"],
                "lag": entry["lag1_in_id_order"]["rho"],
            }
            for name, entry in part["variables"].items()
        },
    }


def selector_runs(report):
    """Every run of the selector, labelled, in table order."""
    runs = {
        f"ID rotation {name.removeprefix('id_rotation')}": run
        for name, run in report["id_blocks"]["rotations"].items()
    }
    runs |= {label: report["flux_blocks"][key] for key, label in FLUX.items()}
    runs |= {f"Redraw {seed}": run for seed, run in report["original_redraws"].items()}
    return runs | {"Official transfer": report["official_transfer"]}


def refit_inputs(report):
    names = ("expected_archives", "compared_archives", "compared_arrays", "levels", "errors")
    return {**pick(report, names), "numpy": report["packages"]["numpy"]}


def refit_counts(archives):
    """Counts recomputed from the per-archive records, not copied from the report's totals."""
    records = list(archives.values())
    checks = [ok for record in records for ok in record["high_calls_match_by_model"].values()]
    return {
        "archives": len(records),
        "levels": dict(Counter(record["level"] for record in records)),
        "arrays": sum(record["array_count"] for record in records),
        "different_arrays": sum(len(record["array_differences"]) for record in records),
        "policy_changed": sum(not record["selected_policy_matches"] for record in records),
        "high_checks": len(checks),
        "high_agree": sum(checks),
        "high_all": sum(all(record["high_calls_match_by_model"].values()) for record in records),
    }


def change(record, path):
    """Shipped and Linux value of one metric that moved. A KeyError means it did not move."""
    entry = record["metric_changes"][path]
    return entry["reference"], entry["refit"]


def esa_row(name, record):
    seed, split = name.removeprefix("esa_seed").removesuffix("_predictions.npz").split("_")
    calls = record["high_calls_match_by_model"]
    return {
        "seed": int(seed),
        "official": split == "official",
        "arrays": record["array_count"],
        "different_arrays": len(record["array_differences"]),
        "policy_same": record["selected_policy_matches"],
        "high_agree": sum(calls.values()),
        "models": len(calls),
        "nonfloor": change(record, f"{HURDLE}/nonfloor_mae"),
    }


def linux_inputs(report):
    """Counts and the few ESA quantities the text quotes, all from the Linux comparison."""
    archives = report["archives"]
    groups = {
        key: {name: record for name, record in archives.items() if name.startswith(f"{key}_")}
        for key in DATASETS
    }
    if sum(map(len, groups.values())) != len(archives):
        raise ValueError("an archive belongs to neither dataset")
    counts = {"all": refit_counts(archives)} | {k: refit_counts(g) for k, g in groups.items()}
    total = counts["all"]
    reported = (report["compared_archives"], report["compared_arrays"], report["levels"])
    if (total["archives"], total["arrays"], total["levels"]) != reported:
        raise ValueError("the report's totals do not follow from its archives")
    official = archives[OFFICIAL]
    rows = sorted(
        (esa_row(name, record) for name, record in groups["esa"].items()),
        key=lambda row: (row["seed"], row["official"]),
    )
    return {
        "counts": counts,
        "esa": rows,
        "official": {
            "nonfloor": change(official, f"{HURDLE}/nonfloor_mae"),
            "loss": change(official, f"{HURDLE}/esa_loss"),
            "false": change(official, f"{HURDLE}/fp"),
            "direct_hits": change(official, "/models/direct/tp"),
            "tail": change(official, "/intervals/direct/coverage/high/mondrian/coverage"),
            "marginal": change(official, "/intervals/direct/coverage/high/marginal/coverage"),
        },
    }


def loss_relation(run, split="official"):
    """Challenge loss of the guarded hurdle against persistence. None means no true high call."""
    row = run["splits"][split]
    loss, base = row["decision_hurdle"]["esa_loss"], row["persistence"]["esa_loss"]
    if loss is None or loss > base:
        return "worse"
    return "better" if loss < base else "tie"


def sensitivity_group(runs, baseline):
    """Counts for one group of fits, recomputed from the per-run records."""
    official = Counter(loss_relation(run) for run in runs)
    losses = [run["splits"]["official"]["decision_hurdle"]["esa_loss"] for run in runs]
    diff = {
        (split, key): [
            run["splits"][split]["decision_hurdle_minus_persistence"][key] for run in runs
        ]
        for split in ("test", "official")
        for key in ("mae", "nonfloor_mae")
    }
    return {
        "runs": len(runs),
        "policy_differs": sum(
            run["selected_policy"] != baseline["selected_policy"] for run in runs
        ),
        "flipped": sum(
            run["official_decision_hurdle_high_call_flips_vs_baseline"] > 0 for run in runs
        ),
        "test": dict(Counter(loss_relation(run, "test") for run in runs)),
        "official": {name: official.get(name, 0) for name in ("tie", "worse", "better")},
        "loss_range": (min(losses), max(losses)),
        "mae_lower": {s: sum(v < 0 for v in diff[s, "mae"]) for s in ("test", "official")},
        "nonfloor_lower": {
            s: sum(v < 0 for v in diff[s, "nonfloor_mae"]) for s in ("test", "official")
        },
        "nonfloor_worse_seeds": {
            s: [run["xgboost_seed"] for run, v in zip(runs, diff[s, "nonfloor_mae"]) if v >= 0]
            for s in ("test", "official")
        },
    }


def sensitivity_row(label, run):
    official = run["splits"]["official"]
    policy, change = run["selected_policy"], official["decision_hurdle_minus_persistence"]
    return {
        "label": label,
        "threshold": policy["hurdle_threshold"],
        "blend": policy["blend_weight"],
        "flipped": run["official_decision_hurdle_high_call_flips_vs_baseline"],
        "false": official["decision_hurdle"]["fp"],
        "loss": official["decision_hurdle"]["esa_loss"],
        "mae": change["mae"],
        "nonfloor": change["nonfloor_mae"],
    }


def sensitivity_inputs(report):
    """Counts of the XGBoost seed and thread sensitivity, recomputed from the per-run records."""
    runs = report["runs"]
    (baseline,) = [run for run in runs if run["is_baseline"]]
    seeds = {name: [r for r in runs if r["group"] == name] for name in SEED_GROUPS}
    threads = [run for run in runs if run["group"] == THREADS]
    if len(runs) != sum(map(len, seeds.values())) + len(threads):
        raise ValueError("a run belongs to no group")
    if any(run["n_jobs"] != 4 for group in seeds.values() for run in group):
        raise ValueError("the seed groups must keep the baseline thread count")
    groups = {name: sensitivity_group(group, baseline) for name, group in seeds.items()}
    groups[THREADS] = sensitivity_group(threads, baseline)
    for name, group in seeds.items():
        reported = report["summary"][name]["official"]
        counts = groups[name]["official"]
        if (
            reported["runs_equal_to_persistence_loss"],
            reported["runs_above_persistence_loss"],
            reported["runs_below_persistence_loss"],
        ) != (counts["tie"], counts["worse"], counts["better"]):
            raise ValueError("the report's summary does not follow from its runs")
    pooled = sensitivity_group([run for group in seeds.values() for run in group], baseline)
    by_seed = {run["xgboost_seed"]: run for group in seeds.values() for run in group}
    selected = [sensitivity_row(f"Seed {seed}", by_seed[seed]) for seed in SELECTED_SEEDS]
    selected.append(sensitivity_row("Seed 42, 4 threads (recorded)", baseline))
    selected += [
        sensitivity_row(f"Seed 42, {run['n_jobs']} thread{'s' * (run['n_jobs'] > 1)}", run)
        for run in threads
    ]
    return {"pooled": pooled, "groups": groups, "selected": selected}


def signed(value, digits=3):
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def interval(entry):
    low, high = entry["ci95"]
    return f"[{signed(low)},{signed(high)}]"


def contrast(entry):
    return f"${signed(entry['difference'])}$ ${interval(entry)}$"


def challenge_loss(row):
    """Every rendered run contains high-risk events, so null means no high forecast."""
    return r"$\infty$" if row["esa_loss"] is None else number(row["esa_loss"])


def flagged(sets, tolerance):
    return sets[f"{float(tolerance)}"]["atom_above"]["count"]


def detection(sets, tolerance):
    """Share of all rows implied above -30 plus the tolerance."""
    row = sets[f"{float(tolerance)}"]
    counts = [row[name] for name in ("atom_above", "non_atom_above")]
    return sum(c["count"] for c in counts) / sum(c["of"] for c in counts)


def floor_macros(floor):
    raw, train, rest = (floor["tables"][name] for name in TABLES)
    counts, tolerance, everything = raw["counts"], raw["tolerance"], raw["sets"]["all_messages"]
    top = raw["reconstruction"]["by_scaling_band"]["implied"][BANDS[-1]]
    geometry, body = (
        raw["secondary"][name]["all_messages"]["by_tolerance"]["0.1"]["atom_above"]
        for name in ("geometry", "implied_finite_body")
    )
    maximum, exceptions, band = raw["maximum"], raw["exceptions"], raw["band"]
    return {
        "RawAtoms": f"{counts['atom_rows']:,}",
        "RawAtomEvents": f"{counts['events_with_an_atom_message']:,}",
        "TrainRows": f"{train['counts']['rows']:,}",
        "Overlap": f"{floor['matched']:,}",
        "RestAtoms": f"{rest['counts']['atom_rows']:,}",
        "Tolerance": f"{tolerance:g}",
        "AtomAbove": flagged(everything, 0),
        "AtomAboveValue": f"{max(row[2] for row in raw['atom_above']):.4f}",
        "AtomFlagged": flagged(everything, tolerance),
        "Exceptions": exceptions["messages"],
        "ExceptionEvents": exceptions["events"],
        "ExceptionBody": exceptions["finite_body"]["above_minus30"],
        "ErrorWithin": percent(raw["reconstruction"]["implied"]["all"]["within"]["0.1"]),
        "SigmaWithin": percent(
            raw["reconstruction"]["implied_if_factor_scaled_sigma"]["within"]["0.1"]
        ),
        "ScaleMinimum": number(raw["scaling"]["smallest_scaling_on_atom"], 1),
        "TopRows": f"{top['rows']:,}",
        "TopWithin": percent(top["within"]["0.1"]),
        "TopUnder": percent(top["underestimated_by_more_than"]["0.5"]),
        "TopUpper": number(top["extreme_quantiles"]["0.999"]),
        **{
            f"Closer{name}": f"{raw['closer'][key]['count']:,}"
            for name, key in (
                ("", "all_messages"),
                ("Final", "final_message_per_event"),
                ("Random", "random_message_per_event"),
            )
        },
        **{
            f"Closer{name}Of": f"{raw['closer'][key]['of']:,}"
            for name, key in (
                ("", "all_messages"),
                ("Final", "final_message_per_event"),
                ("Random", "random_message_per_event"),
            )
        },
        "JustAbove": raw["just_above"]["of"],
        "JustAboveAtoms": raw["just_above"]["count"],
        "SmallestReport": f"{raw['smallest_report']:.4f}",
        "DetectAll": percent(detection(everything, tolerance)),
        "DetectFinal": percent(detection(raw["sets"]["final_message_per_event"], tolerance)),
        "DetectRandom": percent(detection(raw["sets"]["random_message_per_event"], tolerance)),
        "DetectBand": percent(raw["band_detection"]["all_messages"]),
        "BandRows": f"{band['rows']:,}",
        "BandAtomShare": percent(band["atoms"] / band["rows"]),
        "BandOther": f"{band['rows'] - band['atoms']:,}",
        "BandOtherAbove": f"{band['non_atom_detected']:,}",
        "BandOtherShare": percent(band["non_atom_detected"] / (band["rows"] - band["atoms"])),
        "ResidualRows": f"{raw['residual']['rows']:,}",
        "ResidualHalf": percent(raw["residual"]["shares"]["0.5"]),
        "ResidualOne": percent(raw["residual"]["shares"]["1"]),
        "ResidualFive": percent(raw["residual"]["shares"]["5"]),
        **step_macros(raw["implied_bands"]),
        "MaximumAbove": maximum["reported_above_maximum_by_tolerance"]["0.0"]["non_atom"]["count"],
        "MaximumLargest": number(maximum["largest_excess"]["non_atom"]),
        "GeometryWithin": percent(raw["reconstruction"]["geometry"]["all"]["within"]["0.1"]),
        "GeometryAbove": f"{geometry['count']:,}",
        "BodyAbove": body["count"],
    }


def step_macros(table):
    """Messages at -30 in the implied-risk bins on either side of -30."""
    bins = {(row[0], row[1]): row for row in table["rows"]}
    values = {}
    for name, edges in (("Below", (-30.1, -30.0)), ("Above", (-30.0, -29.9))):
        _low, _high, total, atoms, _other, _error = bins[edges]
        values |= {f"Step{name}Atoms": f"{atoms:,}", f"Step{name}": f"{total:,}"}
    return values


def selector_macros(selector):
    pooled, runs = selector["pooled"], selector["runs"]
    policies, contrasts = pooled["policies"], pooled["contrasts"]["hard_selector"]
    values = {
        "Events": f"{pooled['test']['events']:,}",
        "High": pooled["test"]["high_events"],
        "DirectShare": percent(pooled["direct_share"]["hard_selector"]["share"]),
        "BrierRaw": number(pooled["atom_brier"]["uncalibrated"]),
        "BrierCal": number(pooled["atom_brier"]["calibrated"]),
    }
    persistence, guarded = policies["persistence"], policies["guarded"]
    for name, row in (("Persist", persistence), ("Guarded", guarded)):
        values |= {
            f"{name}Loss": challenge_loss(row),
            f"{name}Hits": row["tp"],
            f"{name}False": row["fp"],
            f"{name}Cost": number(row["unreviewed_cost"]),
        }
    values |= {
        "DirectHits": policies["direct"]["tp"],
        "SafeMAE": number(policies["safeguarded_direct"]["mae"]),
        "HardMAE": number(policies["hard_selector"]["mae"]),
        "GuardedNon": number(guarded["non_atom_mae"]),
        "HardNon": number(policies["hard_selector"]["non_atom_mae"]),
        "PlugNon": number(policies["plug_in_selector"]["non_atom_mae"]),
        "Versus": signed(contrasts["guarded"]["mae"]["difference"]),
    }
    primary, implied = contrasts["constant_blend"], selector["implied"]["id_blocks"]
    changed = {
        name: runs[label]["hard_selector_minus"]["constant_blend"]["mae"]
        for name, label in (
            ("OfficialPrimary", "Official transfer"),
            ("ShiftUp", FLUX["low_to_high"]),
            ("ShiftDown", FLUX["high_to_low"]),
        )
    }
    for name, entry in {
        "Primary": primary["mae"],
        "PrimaryAtom": primary["atom_mae"],
        "PrimaryNon": primary["non_atom_mae"],
        "PlugIn": pooled["contrasts"]["plug_in_selector"]["constant_blend"]["mae"],
        "Uncal": pooled["ablations"]["uncalibrated_probability"]["hard_selector_minus"]["mae"],
        "Shuffle": pooled["ablations"]["shuffled_probability"]["hard_selector_minus"]["mae"],
        "Implied": implied["hard_selector"]["mae"],
        "ImpliedGuarded": implied["guarded"]["mae"],
        **changed,
    }.items():
        values |= {name: signed(entry["difference"]), f"{name}CI": interval(entry)}
    last = runs["ID rotation 4"]
    values["UnguardedHits"] = last["policies"]["guarded"]["tp"]
    values["UnguardedPersist"] = last["policies"]["persistence"]["tp"]
    values["UnguardedHigh"] = last["test"]["high_events"]
    # Rotations 0 to 3. The tests check that persistence finds the same number there.
    rest = [run for label, run in runs.items() if label.startswith("ID") and run is not last]
    values["RestGuardedHits"] = sum(run["policies"]["guarded"]["tp"] for run in rest)
    values["RestHigh"] = sum(run["test"]["high_events"] for run in rest)
    values["PersistMAE"] = number(persistence["mae"])
    for name, label in (("ShiftUp", FLUX["low_to_high"]), ("ShiftDown", FLUX["high_to_low"])):
        run = runs[label]
        policy = run["policies"]
        values |= {
            f"{name}High": run["test"]["high_events"],
            f"{name}Hits": policy["guarded"]["tp"],
            f"{name}PersistMAE": number(policy["persistence"]["mae"]),
            f"{name}SafeMAE": number(policy["safeguarded_direct"]["mae"]),
            f"{name}HardMAE": number(policy["hard_selector"]["mae"]),
            f"{name}PersistLoss": challenge_loss(policy["persistence"]),
        }
    # High to low: the tests check that both losses are equal, as the text says.
    values["ShiftUpGuardedLoss"] = challenge_loss(runs[FLUX["low_to_high"]]["policies"]["guarded"])
    shuffle = selector["shuffle"]
    low, high = shuffle["range"]
    gap_low, gap_high = shuffle["hard_selector_minus_shuffled"]["range"]
    values |= {
        "ShuffleRepeats": shuffle["repeats"],
        "ShuffleMean": number(shuffle["mean_mae"]),
        "ShuffleRange": f"{number(low)}--{number(high)}",
        "ShuffleGapMean": signed(shuffle["hard_selector_minus_shuffled"]["mean"]),
        "ShuffleGapRange": f"[{signed(gap_low)},{signed(gap_high)}]",
    }
    order = selector["order"]
    values["OrderConsecutive"] = percent(order["consecutive"]["share"])
    for name, key in (("Target", "target"), ("Flux", "f10")):
        entry = order["variables"][key]
        values[f"Order{name}Trend"] = signed(entry["trend"])
        values[f"Order{name}Lag"] = signed(entry["lag"])
    values["TruthMAE"] = number(pooled["ablations"]["true_atom_label"]["mae"])
    return values


def linux_macros(linux):
    counts, official = linux["counts"], linux["official"]
    total, esa, sim = counts["all"], counts["esa"], counts["sim"]
    redraw = next(row for row in linux["esa"] if row["seed"] == 44)
    return {
        "LinuxArchives": total["archives"],
        "LinuxArrays": f"{total['arrays']:,}",
        "LinuxArraysDiffer": f"{total['different_arrays']:,}",
        "LinuxPolicy": total["policy_changed"],
        "LinuxHighAgree": total["high_agree"],
        "LinuxHighChecks": total["high_checks"],
        "LinuxHighAll": total["high_all"],
        "LinuxEsaArchives": esa["archives"],
        "LinuxEsaPolicy": esa["policy_changed"],
        "LinuxSimArchives": sim["archives"],
        "LinuxSimPolicy": sim["policy_changed"],
        "LinuxShippedNonfloor": number(official["nonfloor"][0]),
        "LinuxNonfloor": number(official["nonfloor"][1]),
        "LinuxShippedLoss": number(official["loss"][0]),
        "LinuxLoss": number(official["loss"][1]),
        "LinuxShippedFalse": official["false"][0],
        "LinuxFalse": official["false"][1],
        "LinuxShippedTail": percent(official["tail"][0]),
        "LinuxTail": percent(official["tail"][1]),
        "LinuxShippedMarginal": percent(official["marginal"][0]),
        "LinuxMarginal": percent(official["marginal"][1]),
        "LinuxRedrawShipped": number(redraw["nonfloor"][0]),
        "LinuxRedrawNonfloor": number(redraw["nonfloor"][1]),
    }


def sensitivity_macros(sensitivity):
    pooled = sensitivity["pooled"]
    low, high = pooled["loss_range"]
    (worst,) = pooled["nonfloor_worse_seeds"]["official"]
    row = next(r for r in sensitivity["selected"] if r["label"] == f"Seed {worst}")
    return {
        "SensFits": pooled["runs"],
        "SensTie": pooled["official"]["tie"],
        "SensWorse": pooled["official"]["worse"],
        "SensBetter": pooled["official"]["better"],
        "SensTestTie": pooled["test"]["tie"],
        "SensMaeLower": pooled["mae_lower"]["official"],
        "SensPolicy": pooled["policy_differs"],
        "SensLossLow": number(low),
        "SensLossHigh": number(high),
        "SensWorstSeed": worst,
        "SensWorstNonfloor": signed(row["nonfloor"]),
    }


def macros(floor, selector, refit, linux, sensitivity):
    values = {
        **floor_macros(floor),
        **selector_macros(selector),
        "RefitArchives": refit["levels"]["byte-identical"],
        "RefitArrays": f"{refit['compared_arrays']:,}",
        "RefitNumpy": refit["numpy"],
        **linux_macros(linux),
        **sensitivity_macros(sensitivity),
    }
    return [rf"\newcommand{{\Round{name}}}{{{value}}}" for name, value in values.items()]


def floor_table(floor):
    lines = [
        r"\newcommand{\RoundFloorTable}{%",
        r"\begin{tabular}{llrrrrrrr}\hline",
        r" & & \multicolumn{3}{c}{Reported at $-30$} & \multicolumn{2}{c}{Reported above $-30$}"
        r" & \multicolumn{2}{c}{Implied $>-29.9$, \%}\\",
        r"Table & Messages & Rows & Implied $>-30$ & $>-29.9$ & Rows & Implied $\leq-30$"
        r" & All rows & Atom's band\\\hline",
    ]
    for name, label in TABLES.items():
        table = floor["tables"][name]
        for key, title in MESSAGE_SETS.items():
            sets = table["sets"][key]
            other = sets["0.0"]["non_atom_above"]
            cells = [
                label if key == "all_messages" else "",
                title,
                f"{sets['0.0']['atom_above']['of']:,}",
                str(flagged(sets, 0)),
                str(flagged(sets, 0.1)),
                f"{other['of']:,}",
                str(other["of"] - other["count"]),
                percent(detection(sets, 0.1)),
                percent(table["band_detection"].get(key)),
            ]
            lines.append(" & ".join(cells) + r"\\")
        lines[-1] += r"\hline"
    return [*lines, r"\end{tabular}}"]


def error_table(floor):
    raw = floor["tables"]["zenodo_raw"]
    estimates = {
        "implied": "Implied",
        "implied_finite_body": "With finite body",
        "geometry": "Geometry",
    }
    lines = [
        r"\newcommand{\RoundErrorTable}{%",
        r"\begin{tabular}{llrrrrrrrr}\hline",
        r" & & \multicolumn{2}{c}{Rows} & \multicolumn{4}{c}{Error quantile}"
        r" & \multicolumn{2}{c}{Share, \%}\\",
        r"Estimate & Scaling & Above $-30$ & At $-30$ & 5\% & 50\% & 95\% & 99.9\%"
        r" & Within 0.1 & Low by $>0.5$\\\hline",
    ]
    for key, label in estimates.items():
        for band in BANDS:
            row = raw["reconstruction"]["by_scaling_band"][key][band]
            tail = row["extreme_quantiles"]["0.999"]
            cells = [
                label if band == BANDS[0] else "",
                band,
                f"{row['rows']:,}",
                f"{raw['scaling']['scaling_band_counts'][band]['atom']:,}",
                *(f"${signed(row['quantiles'][q])}$" for q in ("0.05", "0.5", "0.95")),
                f"${signed(tail)}$",
                percent(row["within"]["0.1"]),
                percent(row["underestimated_by_more_than"]["0.5"]),
            ]
            lines.append(" & ".join(cells) + r"\\")
        lines[-1] += r"\hline"
    return [*lines, r"\end{tabular}}"]


def policy_table(selector):
    pooled = selector["pooled"]
    lines = [
        r"\newcommand{\RoundPolicyTable}{%",
        r"\begin{tabular}{lrrrrrrrrrl}\hline",
        r" & \multicolumn{3}{c}{MAE} & & \multicolumn{2}{c}{High calls} & Proxy"
        r" & High-risk & Review & Hard selector minus\\",
        r"Policy & All & Atom & Non-atom & $L$ & True & False & cost & coverage, \% & \%"
        r" & policy, MAE\\\hline",
    ]
    for key, label in POLICIES.items():
        row = pooled["policies"][key]
        # The report pools no contrast between the hard and the other two probability rules.
        difference = pooled["contrasts"]["hard_selector"].get(key)
        cells = [
            label,
            *(number(row[metric]) for metric in METRICS),
            challenge_loss(row),
            str(row["tp"]),
            str(row["fp"]),
            number(row["unreviewed_cost"]),
            percent(row["coverage"]["high"]["share"]),
            percent(row["review"]["share"]),
            contrast(difference["mae"]) if difference else "--",
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def run_table(selector):
    lines = [
        r"\newcommand{\RoundRunTable}{%",
        r"\begin{tabular}{lrrrcrrrrrrrl}\hline",
        r" & & & & & & Direct & \multicolumn{4}{c}{MAE} & \multicolumn{1}{c}{$L$}"
        r" & Hard minus\\",
        r"Run & Events & High & Mass & Guard & $\tau$ & used, \% & P & G & S & H & P / G"
        r" & constant blend, MAE\\\hline",
    ]
    for label, run in selector["runs"].items():
        policies, threshold = run["policies"], run["choices"]["hard_selector"]
        names = ("persistence", "guarded", "safeguarded_direct", "hard_selector")
        cells = [
            label,
            f"{run['test']['events']:,}",
            str(run["test"]["high_events"]),
            number(run["test"]["atom_mass"]),
            "yes" if run["fitted"]["guarded_keeps_persistence_high"] else "no",
            "never" if threshold is None else number(threshold, 2),
            percent(run["direct_share"]["hard_selector"]["share"]),
            *(number(policies[name]["mae"]) for name in names),
            " / ".join(challenge_loss(policies[name]) for name in names[:2]),
            contrast(run["hard_selector_minus"]["constant_blend"]["mae"]),
        ]
        lines.append(" & ".join(cells) + r"\\")
        if label in ("ID rotation 4", FLUX["high_to_low"], "Redraw 46"):
            lines[-1] += r"\hline"
    return [*lines, r"\hline\end{tabular}}"]


def ablation_table(selector):
    pooled, implied = selector["pooled"], selector["implied"]
    lines = [
        r"\newcommand{\RoundAblationTable}{%",
        r"\begin{tabular}{lrlll}\hline",
        r"Comparison & MAE & All & Atom & Non-atom\\\hline",
        r"\multicolumn{5}{l}{Hard selector minus the same rule with another score}\\",
    ]
    for key, label in ABLATIONS.items():
        row = pooled["ablations"][key]
        cells = [
            label,
            number(row["mae"]),
            *(contrast(row["hard_selector_minus"][metric]) for metric in METRICS),
        ]
        lines.append(" & ".join(cells) + r"\\")
    lines[-1] += r"\hline"
    blocks = {"id_blocks": "ID blocks", **FLUX}
    lines.append(r"\multicolumn{5}{l}{Policy with implied-risk features minus without}\\")
    for block, title in blocks.items():
        for key in ("guarded", "direct", "hard_selector"):
            cells = [
                f"{title}, {POLICIES[key].lower()}",
                "",
                *(contrast(implied[block][key][metric]) for metric in METRICS),
            ]
            lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def linux_count_table(linux):
    lines = [
        r"\newcommand{\RoundLinuxCountTable}{%",
        r"\begin{tabular}{lrrrrrr}\hline",
        r" & & & & & \multicolumn{2}{c}{Same high-call set}\\",
        r"Set & Archives & Arrays & Arrays differing & Policy changed & Model checks"
        r" & Archives, all models\\\hline",
    ]
    for key, label in {"all": "All", **DATASETS}.items():
        row = linux["counts"][key]
        cells = [
            label,
            str(row["archives"]),
            f"{row['arrays']:,}",
            f"{row['different_arrays']:,}",
            str(row["policy_changed"]),
            f"{row['high_agree']}/{row['high_checks']}",
            str(row["high_all"]),
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def linux_esa_table(linux):
    lines = [
        r"\newcommand{\RoundLinuxEsaTable}{%",
        r"\begin{tabular}{llrcrrr}\hline",
        r" & & & & & \multicolumn{2}{c}{Guarded non-floor MAE}\\",
        r"Seed & Split & Arrays differing & Same policy & Same high calls"
        r" & Shipped & Linux\\\hline",
    ]
    for row in linux["esa"]:
        cells = [
            str(row["seed"]),
            "official" if row["official"] else "local test",
            f"{row['different_arrays']}/{row['arrays']}",
            "yes" if row["policy_same"] else "no",
            f"{row['high_agree']}/{row['models']}",
            *(number(value) for value in row["nonfloor"]),
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def sensitivity_group_table(sensitivity):
    lines = [
        r"\newcommand{\RoundSensGroupTable}{%",
        r"\begin{tabular}{lrrrrrrrr}\hline",
        r" & & & \multicolumn{3}{c}{Official loss against persistence} &"
        r" & \multicolumn{2}{c}{Lower than persistence}\\",
        r"Fits & Runs & Policy differs & Tie & Worse & Better & Range & MAE & Non-floor\\\hline",
    ]
    names = {**SEED_GROUPS, THREADS: "Seed 42, 1 and 2 threads"}
    for key, label in names.items():
        group = sensitivity["groups"][key]
        low, high = group["loss_range"]
        cells = [
            label,
            str(group["runs"]),
            str(group["policy_differs"]),
            *(str(group["official"][name]) for name in ("tie", "worse", "better")),
            f"{number(low)}--{number(high)}",
            f"{group['mae_lower']['official']}/{group['runs']}",
            f"{group['nonfloor_lower']['official']}/{group['runs']}",
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def sensitivity_run_table(sensitivity):
    lines = [
        r"\newcommand{\RoundSensRunTable}{%",
        r"\begin{tabular}{lrrrrrrr}\hline",
        r" & \multicolumn{2}{c}{Selected} & & & & \multicolumn{2}{c}{Minus persistence}\\",
        r"Fit & Threshold & Blend & High calls flipped & False high calls & Loss & MAE"
        r" & Non-floor\\\hline",
    ]
    for row in sensitivity["selected"]:
        cells = [
            row["label"],
            f"{row['threshold']:g}",
            f"{row['blend']:g}",
            str(row["flipped"]),
            str(row["false"]),
            number(row["loss"]),
            signed(row["mae"]),
            signed(row["nonfloor"]),
        ]
        lines.append(" & ".join(cells) + r"\\")
    return [*lines, r"\hline\end{tabular}}"]


def render_tex(floor, selector, refit, linux, sensitivity):
    lines = [
        "% Generated by scripts/render_round2.py; do not hand-edit.",
        f"% Input digest: {digest(floor, selector, refit, linux, sensitivity)}",
        *macros(floor, selector, refit, linux, sensitivity),
        *floor_table(floor),
        *error_table(floor),
        *policy_table(selector),
        *run_table(selector),
        *ablation_table(selector),
        *linux_count_table(linux),
        *linux_esa_table(linux),
        *sensitivity_group_table(sensitivity),
        *sensitivity_run_table(sensitivity),
    ]
    return "\n".join(lines) + "\n"


# Figures. Both panels of each figure read the same inputs as the tables.


def draw_step(ax, floor):
    """Share of messages reported at exactly -30, by implied risk."""
    table = floor["tables"]["zenodo_raw"]["implied_bands"]
    rows = [r for r in table["rows"] if r[0] is not None and r[1] is not None]
    rows = [r for r in rows if r[0] >= -40 and r[1] <= -25]
    for i, (low, high, total, atoms, _other, _error) in enumerate(rows):
        ax.bar(i, 100 * atoms / total, 0.8, color=BLUE)
        ax.text(
            i,
            100 * atoms / total + 2,
            f"{atoms:,}/\n{total:,}",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=5.6,
        )
    edge = next(i for i, r in enumerate(rows) if r[0] == -30) - 0.5
    ax.axvline(edge, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    edges = [rows[0][0], *(row[1] for row in rows)]
    ax.set_xticks(
        [i - 0.5 for i in range(len(edges))],
        [f"{edge:g}".replace("-", "\u2212") for edge in edges],
        fontsize=6,
    )
    ax.set_ylim(0, 122)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Risk implied by the released maximum, log10")
    ax.set_ylabel("Messages reported at \u221230, %")
    ax.set_title("(a) Share reported at \u221230, by implied risk", loc="left")


def draw_error(ax, floor):
    raw = floor["tables"]["zenodo_raw"]
    counts = raw["scaling"]["scaling_band_counts"]
    ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
    for i, band in enumerate(BANDS):
        q = raw["reconstruction"]["by_scaling_band"]["implied"][band]["quantiles"]
        first = i == 0
        ax.plot(
            [i, i],
            [q["0.01"], q["0.99"]],
            color=BLUE,
            linewidth=1.2,
            label="1st to 99th percentile" if first else None,
        )
        ax.plot(
            [i, i],
            [q["0.05"], q["0.95"]],
            color=BLUE,
            linewidth=6,
            solid_capstyle="butt",
            label="5th to 95th percentile" if first else None,
        )
        ax.plot(
            i,
            q["0.5"],
            "o",
            color=INK,
            markersize=4,
            markeredgecolor="white",
            zorder=4,
            label="Median" if first else None,
        )
    ax.set_xticks(
        range(len(BANDS)),
        [f"{band}\nn = {counts[band]['non_atom']:,}" for band in BANDS],
        fontsize=6.4,
    )
    ax.set_xlim(-0.5, len(BANDS) - 0.5)
    ax.text(
        2.42,
        -4.75,
        f"All {counts[BANDS[-1]]['atom']:,} reports at \u221230\nfall in the last band.\n"
        "Their error is unobservable.",
        ha="right",
        va="bottom",
        color=INK,
        fontsize=6.4,
    )
    ax.set_ylim(-4.9, 0.3)
    ax.set_xlabel("Released scaling factor, reports above \u221230")
    ax.set_ylabel("Implied minus reported risk, log10")
    ax.set_title("(b) Error where reports exceed \u221230", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.33))


def draw_contrasts(ax, selector):
    entries = [("Pooled ID blocks", selector["pooled"]["contrasts"]["hard_selector"])]
    entries += [
        (label, run["hard_selector_minus"])
        for label, run in selector["runs"].items()
        if not label.startswith("Redraw")
    ]
    for i, (label, contrasts) in enumerate(entries):
        entry = contrasts["constant_blend"]["mae"]
        y, color = -i, ORANGE if i == 0 else BLUE
        ax.plot(entry["ci95"], [y, y], color=color, linewidth=2.4 if i == 0 else 1.4)
        ax.plot(entry["difference"], y, "o", color=color, markersize=5.5, markeredgecolor="white")
    ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
    ax.axhline(-0.5, color=GRID, linewidth=0.8)
    ax.set_yticks([-i for i in range(len(entries))], [label for label, _ in entries])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Hard selector minus constant blend, MAE")
    ax.set_title("(a) No demonstrated gain", loc="left")


def draw_tradeoff(ax, selector):
    policies, truth = selector["pooled"]["policies"], selector["pooled"]["ablations"]
    mass = selector["pooled"]["test"]["atom_mass"]
    collapsed = policies["constant_blend"]
    span = (1.3, 5.6)
    ax.plot(
        span,
        [(collapsed["mae"] - mass * atom) / (1 - mass) for atom in span],
        color=MUTED,
        linewidth=0.9,
        linestyle=(0, (4, 3)),
        zorder=1,
    )
    ax.text(3.1, 2.75, f"Same MAE as\nconstant blend ({collapsed['mae']:.3f})", color=MUTED)
    labels = {
        "persistence": ("Persistence", (-4, 5), "right"),
        "guarded": ("Guarded", (0, -11), "center"),
        "direct": ("Direct", (-2, -12), "center"),
        "constant_blend": ("Constant blend*", (7, 3), "left"),
        "hard_selector": ("Hard selector", (7, -6), "left"),
        "plug_in_selector": ("Plug-in", (7, -2), "left"),
        "propensity_blend": ("Propensity blend", (7, -2), "left"),
    }
    for name, (label, offset, align) in labels.items():
        row = policies[name]
        point = (row["atom_mae"], row["non_atom_mae"])
        color = ORANGE if name == "hard_selector" else BLUE
        ax.plot(*point, "o", color=color, markersize=6, markeredgecolor="white", zorder=4)
        ax.annotate(
            label, point, xytext=offset, textcoords="offset points", ha=align, color=INK, zorder=5
        )
    row = truth["true_atom_label"]
    point = (row["atom_mae"], row["non_atom_mae"])
    ax.plot(*point, "o", markerfacecolor="white", markeredgecolor=BLUE, markersize=6, zorder=4)
    ax.annotate(
        "True label\n(not deployable)",
        point,
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        color=INK,
    )
    ax.set_xlim(*span)
    ax.set_ylim(2.6, 8.6)
    ax.set_xlabel("MAE on atom events")
    ax.set_ylabel("MAE on non-atom events")
    ax.set_title("(b) Lower atom error costs non-atom error", loc="left")


def save_figure(path, source, draw_left, draw_right, ratios):
    with matplotlib.rc_context():
        matplotlib.rcdefaults()  # ignore any user matplotlibrc
        matplotlib.rcParams.update(STYLE)
        figure = Figure(figsize=(6.8, 2.75), dpi=300, layout="constrained")
        FigureCanvasAgg(figure)
        left, right = figure.subplots(1, 2, width_ratios=ratios)
        draw_left(left, source)
        draw_right(right, source)
        # Software=None drops the library version string from the file.
        figure.savefig(path, metadata={"Software": None, "Source": digest(source)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--floor", type=Path, default=FLOOR)
    parser.add_argument("--selector", type=Path, default=SELECTOR)
    parser.add_argument("--refit", type=Path, default=REFIT)
    parser.add_argument("--linux", type=Path, default=LINUX)
    parser.add_argument("--sensitivity", type=Path, default=SENSITIVITY)
    parser.add_argument("--tex", type=Path, default=TEX)
    parser.add_argument("--floor-figure", type=Path, default=FLOOR_FIGURE)
    parser.add_argument("--selector-figure", type=Path, default=SELECTOR_FIGURE)
    args = parser.parse_args(argv)
    floor = floor_inputs(load(args.floor))
    selector = selector_inputs(load(args.selector))
    text = render_tex(
        floor,
        selector,
        refit_inputs(load(args.refit)),
        linux_inputs(load(args.linux)),
        sensitivity_inputs(load(args.sensitivity)),
    )
    args.tex.write_text(text, encoding="utf-8", newline="\n")
    save_figure(args.floor_figure, floor, draw_step, draw_error, (1.25, 1))
    save_figure(args.selector_figure, selector, draw_contrasts, draw_tradeoff, (1, 1.15))
    for path in (args.tex, args.floor_figure, args.selector_figure):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
