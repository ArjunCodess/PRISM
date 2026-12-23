"""Round 4 WP5: review queues, costs and risk control (``docs/R4_UTILITY.md``).

    .venv/r2/Scripts/python.exe scripts/r4_utility.py --local   # labels from data/raw, then report
    .venv/r2/Scripts/python.exe scripts/r4_utility.py --check   # replay from saved arrays
    .venv/r2/Scripts/python.exe scripts/r4_utility.py --smoke   # synthetic data, writes nothing

Nothing is fitted. Ranking scores come from the saved WP2 and WP3 predictions. ``--local`` adds one
thing from the raw files, the high-risk indicator of every event, and saves it as
``ml/artifacts/r4/utility/labels.npz``; ``--check`` needs neither raw data nor network and
rebuilds ``experiments/r4/utility.json`` byte for byte. The study is retrospective.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import r4_cascade as C  # noqa: E402
import r4_data  # noqa: E402
import r4_metrics as M  # noqa: E402
import r4_protocol as P  # noqa: E402
import r4_provenance as prov  # noqa: E402
import r4_risk_control as RC  # noqa: E402
import r4_utility as U  # noqa: E402

R4_PACKAGE = {"after": ["cascade", "history"]}

CONFIG_PATH = ROOT / "experiments/r4/utility_config.json"
REPORT_PATH = ROOT / "experiments/r4/utility.json"
LABELS_PATH = ROOT / "ml/artifacts/r4/utility/labels.npz"
PREDICTIONS_PATH = ROOT / "ml/artifacts/r4/history/predictions.csv.gz"
HISTORY_REPORT_PATH = ROOT / "experiments/r4/history.json"
POPULATIONS = ("development", "official")


def require(condition, message):
    if not condition:
        raise SystemExit(f"r4_utility: FAILED: {message}")


# Inputs.


def load_scores(config: dict, population: str, frame: pd.DataFrame) -> dict:
    """Saved ranking scores of one population, in ascending event-ID order."""
    part = frame[frame.population == population]
    tables = {}
    for name, procedure in config["rankings"].items():
        table = part[part.procedure == procedure].sort_values("event_id")
        require(table.event_id.is_unique and len(table), f"{population}: bad {procedure} rows")
        tables[name] = table
    first = tables["latest_risk"]
    ids, fold = first.event_id.to_numpy(), first.outer_fold.to_numpy()
    for name, table in tables.items():
        require(
            np.array_equal(table.event_id.to_numpy(), ids)
            and np.array_equal(table.outer_fold.to_numpy(), fold),
            f"{population}: {name} covers other events or folds",
        )
    scores = {name: t.ranking_score.to_numpy(dtype=float) for name, t in tables.items()}

    cascade = C.read_npz(C.ARTIFACT_DIR / f"{population}.npz")
    order = np.argsort(cascade["event_id"])
    require(np.array_equal(cascade["event_id"][order], ids), "cascade arrays list other events")
    names = cascade["procedures"].tolist()
    for name in ("latest_risk", "cascade"):
        saved = cascade["ranking"][names.index(config["rankings"][name])][order]
        require(np.array_equal(saved, scores[name]), f"{population}: {name} differs from WP2")
    latest = first.raw_forecast.to_numpy(dtype=float)
    require(np.array_equal(latest, scores["latest_risk"]), "latest-risk ranking is not the risk")
    return {"event_id": ids, "fold": fold, "latest": latest, "scores": scores}


def raw_labels() -> dict[str, np.ndarray]:
    """The high-risk indicator of every event. Official labels are read for evaluation only."""
    development = r4_data.load_development().labels
    official = r4_data.load_official_labels(purpose="evaluation")
    arrays = {}
    for population, labels in (("development", development), ("official", official)):
        order = np.argsort(labels.event_id)
        arrays[f"{population}_event_id"] = np.array(labels.event_id)[order]
        arrays[f"{population}_high"] = np.array(labels.high)[order]
    return arrays


def attach(data: dict, labels: dict) -> dict:
    for population, entry in data.items():
        require(
            np.array_equal(labels[f"{population}_event_id"], entry["event_id"]),
            f"{population}: labels and predictions list different events",
        )
        entry["high"] = np.asarray(labels[f"{population}_high"], dtype=bool)
    return data


# Report.


def h3(entry: dict, draws: int, seed: int) -> dict:
    """The frozen H3: one score, one budget, computed with the protocol's own scorer."""
    budget = P.load_protocol()["review"]["budget"]
    y = np.where(entry["high"], M.HIGH_RISK_THRESHOLD, -30.0)
    result = M.compare_found(
        y,
        entry["scores"]["history"],
        entry["scores"]["latest_risk"],
        entry["fold"],
        budget,
        draws,
        seed,
    )
    stratified = result["stratified"]
    supported = result["estimate"] > 0 and stratified["p_value"] <= 0.05
    return {
        "budget": budget,
        "found_difference": result["estimate"],
        "ci": stratified["ci"],
        "p_value_unadjusted": stratified["p_value"],
        "unstratified_ci": result["unstratified"]["ci"],
        "practical_effect": P.load_protocol()["practical_effects"]["high_risk_events_found"],
        "status": "supported before Holm adjustment" if supported else "not supported",
    }


def check_h3_against_wp3(result: dict) -> None:
    saved = json.loads(HISTORY_REPORT_PATH.read_text(encoding="utf-8"))["verdicts"]["H3"]
    require(
        saved["estimate"] == result["found_difference"]
        and saved["ci"] == result["ci"]
        and saved["p_unadjusted"] == result["p_value_unadjusted"],
        "H3 differs from the WP3 report",
    )


def add_composition(queue: dict, scores: dict, entry: dict, alerts, budgets) -> None:
    """How much of each issued queue was already at or above -6, and what it holds there."""
    for budget in budgets:
        for name, score in scores.items():
            mask = U.queue_mask(score, entry["fold"], entry["event_id"], budget)
            queue["budgets"][f"{budget:g}"]["rankings"][name]["composition"] = {
                label: {
                    "reviewed": int((mask & part).sum()),
                    "found": int((mask & part & entry["high"]).sum()),
                }
                for label, part in (("already_alerted", alerts), ("below_threshold", ~alerts))
            }


def queue_section(entry: dict, config: dict, draws: int, seed: int) -> dict:
    """The queue over all eligible events and the escalation queue below -6 at the cutoff."""
    primary = config["primary_budget"]
    budgets = sorted([primary, *config["secondary_budgets"]])
    below = entry["latest"] < M.HIGH_RISK_THRESHOLD
    alerts = ~below
    result = {
        "latest_risk_alert_rule": {
            "alerts": int(alerts.sum()),
            "found": int((alerts & entry["high"]).sum()),
            "missed": int((below & entry["high"]).sum()),
        }
    }
    for name, keep in (("all_events", np.ones(below.size, dtype=bool)), ("escalation", below)):
        scores = {n: s[keep] for n, s in entry["scores"].items()}
        high, fold = entry["high"][keep], entry["fold"][keep]
        queue = U.queue_analysis(
            scores,
            high,
            fold,
            entry["event_id"][keep],
            budgets,
            config["contrasts"],
            draws,
            seed,
        )
        if name == "all_events":
            add_composition(queue, scores, entry, alerts, budgets)
        queue["reviewer"] = U.reviewer_table(queue, config["costs"]["reviewer_accuracy"])
        queue["costs"] = U.cost_analysis(scores, high, fold, queue, config["costs"], primary)
        result[name] = queue
    return result


def scenario_section(data: dict, config: dict, draws: int, seed: int) -> dict:
    prevalence = {p: float(entry["high"].mean()) for p, entry in data.items()}
    targets = {
        str(t): prevalence[t] if t in prevalence else float(t) for t in config["prevalence_targets"]
    }
    budgets = sorted([config["primary_budget"], *config["secondary_budgets"]])
    return {
        "label": "scenario, not an observation: class-conditional score distributions held fixed",
        "source": {
            population: U.prevalence_scenario(
                entry["scores"],
                entry["high"],
                entry["fold"],
                budgets,
                targets,
                config["contrasts"],
                draws,
                seed,
            )
            for population, entry in data.items()
        },
    }


def families(entry: dict, settings: dict) -> dict:
    result = {
        "latest_risk_threshold": RC.score_family(
            entry["latest"], settings["latest_risk_thresholds"], settings["risk_floor"]
        )
    }
    for name, score in entry["scores"].items():
        result[f"{name}_fraction"] = RC.fraction_family(
            score, entry["fold"], entry["event_id"], settings["review_fractions"]
        )
    return result


def apply_selection(selection, labels, matrix, high, baseline) -> dict:
    row = selection.as_dict()
    if selection.state == RC.FEASIBLE:
        row["rule"] = labels[selection.index]
        row["evaluation"] = RC.evaluate_rule(matrix[selection.index], high, baseline)
    else:
        row["rule"] = None
        row["fallback"] = "refer every event; not counted as a success"
        row["evaluation"] = None
    return row


def risk_section(data: dict, config: dict, draws: int) -> dict:
    settings = config["risk_control"]
    delta = 1 - settings["confidence"]
    targets = [settings["target_miss_rate"], *settings["secondary_target_miss_rates"]]
    fractions = [settings["calibration_fraction"], settings["secondary_calibration_fraction"]]
    development, official = data["development"], data["official"]
    dev = families(development, settings)
    off = families(official, settings)
    high = development["high"]
    baseline = {p: e["latest"] >= M.HIGH_RISK_THRESHOLD for p, e in data.items()}
    result: dict = {
        "confidence": settings["confidence"],
        "target_miss_rate": settings["target_miss_rate"],
        "primary_method": settings["primary_method"],
        "guarantee_scope": {
            "latest_risk_threshold": "fixed rule: the bound covers new events exchangeable with "
            "the calibration events",
            "fraction_families": "ranks within a block and cross-fitted scores: the bound covers "
            "only a random calibration subset of these scored events, not newly scored events",
        },
        "positives_needed_with_zero_misses": {
            f"{alpha:g}": {
                "unadjusted": RC.min_positives(alpha, delta),
                **{
                    f"bonferroni_{name}": RC.min_positives(alpha, delta, len(matrix) - 1)
                    for name, (_, matrix) in dev.items()
                },
            }
            for alpha in targets
        },
        "split": {},
        "development_to_official": {},
        "simulation": {},
        "frontier": {},
    }

    for fraction in fractions:
        seed = settings["split_seed"]
        calibration = RC.calibration_split(development["event_id"], fraction, seed)
        part = {
            "calibration_events": int(calibration.sum()),
            "calibration_positives": int(high[calibration].sum()),
            "evaluation_events": int((~calibration).sum()),
            "evaluation_positives": int(high[~calibration].sum()),
            "targets": {},
        }
        for alpha in targets:
            rows: dict = {}
            for name, (labels, matrix) in dev.items():
                rows[name] = {}
                for method in RC.METHODS:
                    selection = RC.select(
                        matrix[:, calibration], high[calibration], alpha, delta, method
                    )
                    rows[name][method] = apply_selection(
                        selection,
                        labels,
                        matrix[:, ~calibration],
                        high[~calibration],
                        baseline["development"][~calibration],
                    )
            part["targets"][f"{alpha:g}"] = rows
        result["split"][f"{fraction:g}"] = part

    for alpha in targets:
        rows = {}
        for name, (labels, matrix) in dev.items():
            rows[name] = {}
            for method in RC.METHODS:
                selection = RC.select(matrix, high, alpha, delta, method)
                rows[name][method] = apply_selection(
                    selection, labels, off[name][1], official["high"], baseline["official"]
                )
        result["development_to_official"][f"{alpha:g}"] = rows

    events = high.size
    sizes = sorted({round(f * events) for f in [*fractions, 1.0]})
    for size in sizes:
        rows = {}
        for alpha in targets:
            rows[f"{alpha:g}"] = {
                name: RC.simulate(
                    matrix,
                    high,
                    size,
                    alpha,
                    delta,
                    draws,
                    prov.rng_stream(settings["split_seed"], "utility-coverage", name, size, alpha),
                )
                for name, (_, matrix) in dev.items()
            }
        result["simulation"][str(size)] = rows

    calibration = RC.calibration_split(
        development["event_id"], settings["calibration_fraction"], settings["split_seed"]
    )
    n_calibration = int(high[calibration].sum())
    for name, (labels, matrix) in dev.items():
        rows = []
        for i, label in enumerate(labels):
            misses = int((~matrix[i, calibration] & high[calibration]).sum())
            rows.append(
                {
                    "rule": label,
                    "calibration_workload": float(matrix[i, calibration].mean()),
                    "calibration_misses": misses,
                    "unadjusted_bound": RC.upper_bound(misses, n_calibration, delta),
                    "bonferroni_bound": RC.upper_bound(
                        misses, n_calibration, delta / (len(matrix) - 1)
                    ),
                    "evaluation": RC.evaluate_rule(
                        matrix[i, ~calibration],
                        high[~calibration],
                        baseline["development"][~calibration],
                    ),
                    "official": RC.evaluate_rule(
                        off[name][1][i], official["high"], baseline["official"]
                    ),
                }
            )
        result["frontier"][name] = rows
    return result


def build_report(data: dict, config: dict, inputs: dict, draws=None, simulations=None) -> dict:
    draws = config["bootstrap"]["draws"] if draws is None else draws
    simulations = config["risk_control"]["simulation_draws"] if simulations is None else simulations
    seed = config["bootstrap"]["seed"]
    return {
        "schema": 1,
        "status": "retrospective: every label was examined in earlier rounds",
        "config_sha256": P.content_digest(config),
        "protocol_sha256": P.content_digest(P.load_protocol()),
        "inputs": inputs,
        "bootstrap": {"draws": draws, "seed": seed},
        "populations": {
            population: {
                "events": int(entry["high"].size),
                "positives": int(entry["high"].sum()),
                "queues": queue_section(entry, config, draws, seed),
            }
            for population, entry in data.items()
        },
        "H3": h3(data["development"], draws, seed),
        "prevalence_scenario": scenario_section(data, config, draws, seed),
        "risk_control": risk_section(data, config, simulations),
    }


def render(report: dict) -> bytes:
    return P.render_manifest(prov.json_safe(report))


def rebuild(config: dict, labels: dict) -> tuple[dict, bytes]:
    frame = pd.read_csv(PREDICTIONS_PATH, float_precision="round_trip")
    data = attach({p: load_scores(config, p, frame) for p in POPULATIONS}, labels)
    paths = [PREDICTIONS_PATH, *(C.ARTIFACT_DIR / f"{p}.npz" for p in POPULATIONS), LABELS_PATH]
    inputs = {p.relative_to(ROOT).as_posix(): prov.file_record(p)["sha256"] for p in paths}
    report = build_report(data, config, inputs)
    check_h3_against_wp3(report["H3"])
    return report, render(report)


def synthetic_data() -> dict:
    """Both populations from the synthetic fixture, with an invented second ranking."""
    data = {}
    for population, seed in (("development", 0), ("official", 1)):
        synthetic = r4_data.synthetic_population(600, seed)
        latest = np.array([h.latest_risk for h in synthetic.histories])
        noise = np.random.default_rng(seed).normal(0, 1, latest.size)
        data[population] = {
            "event_id": np.array(synthetic.labels.event_id),
            "fold": np.arange(latest.size) % (5 if population == "development" else 1),
            "latest": latest,
            "high": np.array(synthetic.labels.high),
            "scores": {"latest_risk": latest, "cascade": latest, "history": latest + noise},
        }
    return data


def smoke(config: dict) -> None:
    """The whole analysis on the synthetic fixture with few draws."""
    report = build_report(synthetic_data(), config, {}, draws=200, simulations=100)
    require(len(render(report)) > 0, "empty report")
    print("r4_utility smoke passed (synthetic data; the numbers mean nothing)")


def summarize(report: dict) -> None:
    for population, entry in report["populations"].items():
        for queue in ("all_events", "escalation"):
            row = entry["queues"][queue]["budgets"]["0.05"]
            found = {n: round(r["found"], 2) for n, r in row["rankings"].items()}
            print(f"{population} {queue}: reviewed {row['reviewed']} at 5%, found {found}")
    h = report["H3"]
    print(f"H3: {h['found_difference']:+g} {h['ci']} p={h['p_value_unadjusted']:.3f} {h['status']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true", help="read labels from data/raw and report")
    mode.add_argument("--check", action="store_true", help="replay from saved arrays")
    mode.add_argument("--smoke", action="store_true", help="synthetic data, writes nothing")
    args = parser.parse_args(argv)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    if args.smoke:
        smoke(config)
        return 0
    if args.local:
        C.write_npz(LABELS_PATH, raw_labels())
        report, encoded = rebuild(config, C.read_npz(LABELS_PATH))
        REPORT_PATH.write_bytes(encoded)
        summarize(report)
        print(f"wrote {REPORT_PATH.relative_to(ROOT).as_posix()} sha256 {prov.sha256(encoded)}")
        return 0
    require(LABELS_PATH.is_file() and REPORT_PATH.is_file(), "run --local first")
    report, encoded = rebuild(config, C.read_npz(LABELS_PATH))
    agrees, how = prov.replay_difference(REPORT_PATH.read_bytes(), encoded)
    require(agrees, f"the rebuilt report differs from experiments/r4/utility.json: {how}")
    summarize(report)
    print(f"r4_utility check passed: {how}; rebuilt sha256 {prov.sha256(encoded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
