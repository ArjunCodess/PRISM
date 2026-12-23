"""Round 4 WP3: does CDM history add to the latest risk? (retrospective)

python scripts/r4_history.py --local       fit every procedure, save predictions, score
python scripts/r4_history.py --check       replay the report from the saved arrays, no raw data
python scripts/r4_history.py --score       rescore, importing the cascade if it exists
python scripts/r4_history.py --benchmark   time one outer fold per family
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

THREADS = "4"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = THREADS
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import r4_cascade as C  # noqa: E402
import r4_data  # noqa: E402
import r4_history as H  # noqa: E402
import r4_metrics as M  # noqa: E402
import r4_protocol as P  # noqa: E402
import r4_provenance as prov  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

ARTIFACTS = ROOT / "ml/artifacts/r4/history"
LABELS_PATH = ARTIFACTS / "labels.npz"
CASCADE_DIR = ROOT / "ml/artifacts/r4/cascade"
OUTPUT = ROOT / "experiments/r4/history.json"
WORKERS = 2
FAMILIES = (
    "latest_risk_model",
    "snapshot_model",
    "unordered_history",
    "ordered_history",
    "sequence_model",
    "cadence_only",
    "latest_cadence",
)
# Families whose logistic-only and boosting-only choices are also recorded.
PER_LEARNER = ("latest_risk_model", "snapshot_model", "unordered_history", "ordered_history")
_DATA: dict = {}


def jobs(config) -> list[tuple[str, int | None]]:
    shuffled = [("ordered_history", seed) for seed in config["controls"]["shuffle_seeds"]]
    return [(family, None) for family in FAMILIES] + shuffled


def data():
    if not _DATA:
        _DATA["development"] = r4_data.load_development()
        _DATA["official"] = r4_data.load_official_histories()
    return _DATA["development"], _DATA["official"]


def run_job(job: tuple[str, int | None]):
    """Outer folds and the official transfer fit of one procedure."""
    family, shuffle_seed = job
    started = time.time()
    development, official = data()
    candidate = H.HistoryCandidate(family, shuffle_seed=shuffle_seed)
    fitted: list = []
    records = P.run_outer_cv(candidate, development, fitted_out=fitted)
    records += P.run_official(candidate, development, official, fitted_out=fitted)
    variants = []
    if shuffle_seed is None and family in PER_LEARNER:
        folds = P.id_block_folds(development.event_ids)
        for model, test_ids in zip(fitted, [*folds, None], strict=True):
            test = (
                official
                if test_ids is None
                else [development.histories[i] for i in development.positions(test_ids)]
            )
            fold = -1 if test_ids is None else model.info["outer_fold"]
            for kind in candidate.kinds:
                variants += P.make_records(
                    list(test),
                    model.predict(test, kind),
                    fold,
                    f"{family}__{kind}",
                    model.forecasts[kind]["learner"],
                    "official" if test_ids is None else P.ID_PARTITION,
                )
    selections = {candidate.procedure: [model.info for model in fitted]}
    if family == "ordered_history" and shuffle_seed is None:
        records += [
            replace(r, procedure="history_ranking")
            for r in records
            if r.procedure == "ordered_history"
        ]
    return records, variants, selections, time.time() - started


def reference_records():
    development, official = data()
    records, selections = [], {}
    for candidate in (P.Persistence(), H.StandInThreshold()):
        fitted: list = []
        records += P.run_outer_cv(candidate, development, fitted_out=fitted)
        records += P.run_official(candidate, development, official, fitted_out=fitted)
        if candidate.procedure == "standin_threshold":
            selections[candidate.procedure] = [model.info for model in fitted]
    return records, selections


# Saved arrays.


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def write_gzip(path: Path, payload: bytes) -> None:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as handle:
        handle.write(payload)
    path.write_bytes(buffer.getvalue())


def read_records(path: Path) -> list[P.PredictionRecord]:
    frame = pd.read_csv(path, float_precision="round_trip", dtype={"selected_config_id": str})
    return P.records_from_frame(frame)


def cascade_records() -> tuple[list, dict]:
    """The WP2 tuned-cascade predictions, if that package has written them.

    The digest covers the arrays that are read, not the archive bytes.
    """
    records, sources = [], {}
    for population in ("development", "official"):
        path = CASCADE_DIR / f"{population}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as saved:
            if float(saved["horizon"]) != 2.0 or str(saved["population"]) != population:
                raise ValueError(f"{path.name}: unexpected horizon or population")
            row = saved["procedures"].tolist().index("tuned_cascade")
            ids, fold = saved["event_id"], saved["outer_fold"]
            raw, challenge = saved["raw"][row], saved["challenge"][row]
            ranking, chosen = saved["ranking"][row], saved["fold_config"][row]
        digest = hashlib.sha256()
        for array in (ids, fold, raw, challenge, ranking):
            digest.update(np.ascontiguousarray(array).tobytes())
        sources[path.name] = digest.hexdigest()
        records += [
            P.PredictionRecord(
                event_id=int(ids[i]),
                outer_fold=int(fold[i]),
                procedure="tuned_cascade",
                horizon=2.0,
                raw_forecast=float(raw[i]),
                challenge_forecast=float(challenge[i]),
                ranking_score=float(ranking[i]),
                selected_config_id=str(chosen[max(int(fold[i]), 0)]),
                partition=P.ID_PARTITION if population == "development" else "official",
                population=population,
            )
            for i in range(ids.size)
        ]
    return records, sources


# Report.


def positive_ranks(frame_records, labels, procedures) -> pd.DataFrame:
    """Rank of every high event inside its outer block (1 is reviewed first)."""
    rows = []
    for procedure in procedures:
        a = M.align_records(frame_records[procedure], labels, procedure)
        high = M.is_high(a["y"])
        for i in np.flatnonzero(high):
            block = a["ranking"][a["fold"] == a["fold"][i]]
            above, tied = (
                int((block > a["ranking"][i]).sum()),
                int((block == a["ranking"][i]).sum()),
            )
            rows.append(
                {
                    "procedure": procedure,
                    "event_id": int(a["event_id"][i]),
                    "outer_fold": int(a["fold"][i]),
                    "rank": above + (tied + 1) / 2,
                    "block_size": int(block.size),
                    "quota_5pct": int(M.review_count(block.size)),
                }
            )
    return pd.DataFrame(rows)


def pr_points(frame_records, labels, procedures) -> pd.DataFrame:
    """Precision and recall at every score where recall changes (pooled across blocks)."""
    rows = []
    for procedure in procedures:
        a = M.align_records(frame_records[procedure], labels, procedure)
        precision, recall, _ = precision_recall_curve(M.is_high(a["y"]), a["ranking"])
        # Arrays run from low to high threshold; keep the best precision per recall level.
        best: dict[float, float] = {}
        for p, r in zip(precision[:-1], recall[:-1], strict=True):
            best[float(r)] = max(float(p), best.get(float(r), 0.0))
        rows += [{"procedure": procedure, "recall": r, "precision": best[r]} for r in sorted(best)]
    return pd.DataFrame(rows)


def contrast_plan(procedures, config) -> list[dict]:
    shuffled = [f"ordered_shuffled_s{s}" for s in config["controls"]["shuffle_seeds"]]
    plan = []

    def add(
        group, challenger, comparator, metric, budget=M.REVIEW_BUDGET, population="development"
    ):
        if challenger in procedures and comparator in procedures:
            plan.append(
                {
                    "group": group,
                    "challenger": challenger,
                    "comparator": comparator,
                    "metric": metric,
                    "budget": budget,
                    "population": population,
                }
            )

    loss_pairs = [
        ("H2", "ordered_history", "tuned_cascade"),
        ("H2_reference", "ordered_history", "standin_threshold"),
        ("H2_reference", "ordered_history", "persistence"),
        ("H2_reference", "standin_threshold", "persistence"),
        ("chronology", "ordered_history", "snapshot_model"),
        ("chronology", "ordered_history", "unordered_history"),
        ("chronology", "ordered_history", "latest_cadence"),
        ("chronology", "ordered_history", "cadence_only"),
        *(("chronology", "ordered_history", s) for s in shuffled),
        ("ladder", "latest_risk_model", "persistence"),
        ("ladder", "snapshot_model", "latest_risk_model"),
        ("ladder", "unordered_history", "snapshot_model"),
        ("ladder", "ordered_history", "latest_risk_model"),
        ("ladder", "sequence_model", "snapshot_model"),
        ("ladder", "sequence_model", "ordered_history"),
        ("ladder", "sequence_model", "persistence"),
    ]
    found_pairs = [
        ("H3", "history_ranking", "persistence"),
        ("chronology", "history_ranking", "snapshot_model"),
        ("chronology", "history_ranking", "unordered_history"),
        ("chronology", "history_ranking", "latest_cadence"),
        ("chronology", "history_ranking", "cadence_only"),
        *(("chronology", "history_ranking", s) for s in shuffled),
        ("ladder", "latest_risk_model", "persistence"),
        ("ladder", "snapshot_model", "latest_risk_model"),
        ("ladder", "unordered_history", "snapshot_model"),
        ("ladder", "history_ranking", "latest_risk_model"),
        ("ladder", "snapshot_model", "persistence"),
        ("ladder", "unordered_history", "persistence"),
        ("ladder", "sequence_model", "snapshot_model"),
        ("ladder", "sequence_model", "history_ranking"),
        ("ladder", "sequence_model", "persistence"),
    ]
    for group, a, b in loss_pairs:
        add(group, a, b, "esa_loss")
    for group, a, b in found_pairs:
        add(group, a, b, "high_risk_found")
    for budget in config["review_budgets"]:
        if budget != M.REVIEW_BUDGET:
            for other in (
                "persistence",
                "latest_risk_model",
                "snapshot_model",
                "unordered_history",
            ):
                add("secondary_budget", "history_ranking", other, "high_risk_found", budget)
    for kind in ("logistic", "hgb"):
        for upper, lower in (
            ("snapshot_model", "latest_risk_model"),
            ("unordered_history", "snapshot_model"),
            ("ordered_history", "unordered_history"),
        ):
            for metric in ("esa_loss", "high_risk_found"):
                add("fixed_learner", f"{upper}__{kind}", f"{lower}__{kind}", metric)
    for group, a, b, metric in (
        ("H2", "ordered_history", "tuned_cascade", "esa_loss"),
        ("H2_reference", "ordered_history", "standin_threshold", "esa_loss"),
        ("H2_reference", "ordered_history", "persistence", "esa_loss"),
        ("chronology", "ordered_history", "unordered_history", "esa_loss"),
        ("chronology", "ordered_history", "snapshot_model", "esa_loss"),
        ("H3", "history_ranking", "persistence", "high_risk_found"),
        ("chronology", "history_ranking", "unordered_history", "high_risk_found"),
        ("chronology", "history_ranking", "snapshot_model", "high_risk_found"),
    ):
        add(group, a, b, metric, population="official")
    return plan


def run_contrast(task):
    item, records, labels = task
    result = M.compare_records(
        records,
        labels,
        item["challenger"],
        item["comparator"],
        metric=item["metric"],
        budget=item["budget"],
    )
    return {**item, **result}


def verdict(contrast: dict, favourable: int, practical: float) -> dict:
    """Unadjusted reading of one hypothesis. H1 belongs to another package."""
    stratified = contrast["stratified"]
    p, estimate = stratified["p_value"], contrast["estimate"]
    direction = estimate * favourable > 0
    if not direction or p > 0.05:
        status = "not supported (cannot be, whatever H1 gives)"
    elif 3 * p <= 0.05:
        status = "supported under any Holm ordering"
    else:
        status = "depends on the Holm ordering with H1"
    return {
        "estimate": estimate,
        "ci": stratified["ci"],
        "p_unadjusted": p,
        "p_holm_upper_bound": min(1.0, 3 * p),
        "favourable_direction": bool(direction),
        "practically_relevant": bool(estimate * favourable >= practical),
        "status": status,
    }


def save_labels() -> None:
    """Write what a replay needs besides the predictions. Call only after every fit."""
    development, official = data()
    labels = {
        "development": development.labels,
        "official": r4_data.load_official_labels(purpose="evaluation"),
    }
    histories = {"development": development.histories, "official": official}
    arrays = {}
    for population, entry in labels.items():
        arrays |= {
            f"{population}_event_id": np.array(entry.event_id),
            f"{population}_final_risk": np.array(entry.final_risk),
            f"{population}_target_time_to_tca": np.array(entry.target_time_to_tca),
            f"{population}_history_sha256": np.array(r4_data.history_digest(histories[population])),
        }
    C.write_npz(LABELS_PATH, arrays)


def load_labels() -> tuple[dict, dict]:
    """Labels and history digests from ``labels.npz``; no raw data is read."""
    saved = C.read_npz(LABELS_PATH)
    P.require_official_access("evaluation")
    labels, digests = {}, {}
    for population, kind in (
        ("development", P.DevelopmentLabels),
        ("official", P.EvaluationLabels),
    ):
        labels[population] = kind(
            saved[f"{population}_event_id"],
            saved[f"{population}_final_risk"],
            saved[f"{population}_target_time_to_tca"],
        )
        digests[population] = str(saved[f"{population}_history_sha256"])
    return labels, digests


def build_report(records, variants, selections, cascade_sources, pool):
    config = H.load_config()
    protocol = P.load_protocol()
    labels, history_sha256 = load_labels()
    grouped: dict = {"development": {}, "official": {}}
    for record in [*records, *variants]:
        grouped[record.population].setdefault(record.procedure, []).append(record)

    summaries: dict = {}
    for population, by_procedure in grouped.items():
        summaries[population] = {}
        for procedure in sorted(by_procedure):
            a = M.align_records(by_procedure[procedure], labels[population], procedure)
            high = M.is_high(a["y"])
            summaries[population][procedure] = {
                **M.pooled_summary(a["y"], a["challenge"], a["fold"]),
                "mae": float(np.mean(np.abs(a["y"] - a["raw"]))),
                "average_precision": float(average_precision_score(high, a["ranking"])),
                "review": {
                    f"{budget:g}": M.review_found(a["y"], a["ranking"], a["fold"], budget)
                    for budget in config["review_budgets"]
                },
            }

    plan = contrast_plan(set(grouped["development"]), config)
    tasks = [
        (
            item,
            grouped[item["population"]][item["challenger"]]
            + grouped[item["population"]][item["comparator"]],
            labels[item["population"]],
        )
        for item in plan
    ]
    contrasts = list(pool.map(run_contrast, tasks))

    main = sorted(p for p in grouped["development"] if "__" not in p)
    ranks = positive_ranks(grouped["development"], labels["development"], main)
    curves = pr_points(grouped["development"], labels["development"], main)
    for procedure, block in ranks.groupby("procedure"):
        summaries["development"][procedure]["positive_ranks"] = {
            "median": float(block["rank"].median()),
            "q75": float(block["rank"].quantile(0.75)),
            "q90": float(block["rank"].quantile(0.9)),
            "max": float(block["rank"].max()),
            "within_5pct": int((block["rank"] <= block["quota_5pct"]).sum()),
        }

    def primary(group, comparator=None, metric=None):
        return next(
            (
                c
                for c in contrasts
                if c["group"] == group
                and c["population"] == "development"
                and (comparator is None or c["comparator"] == comparator)
                and (metric is None or c["metric"] == metric)
            ),
            None,
        )

    h2 = primary("H2")
    effects = protocol["practical_effects"]
    verdicts = {
        "H2": (
            {"comparator": "tuned_cascade"} | verdict(h2, -1, effects["esa_loss_absolute"])
            if h2
            else {"status": "pending: no tuned_cascade predictions were available"}
        ),
        "H3": {"comparator": "persistence"}
        | verdict(primary("H3"), 1, effects["high_risk_events_found"]),
        "note": "Holm spans H1 to H3; H1 is computed elsewhere, so the adjustment here is a bound.",
    }
    report = {
        "schema": 1,
        "status": "retrospective",
        "config_sha256": P.content_digest(config),
        "protocol_sha256": P.content_digest(protocol),
        "history_sha256": history_sha256,
        "predictions_sha256": {
            "main": hashlib.sha256(csv_bytes(P.records_frame(records))).hexdigest(),
            "variants": hashlib.sha256(csv_bytes(P.records_frame(variants))).hexdigest(),
        },
        "cascade_sources_sha256": cascade_sources,
        "verdicts": verdicts,
        "summaries": summaries,
        "contrasts": contrasts,
        "selections": selections,
    }
    payload = (json.dumps(M.json_safe(report), indent=1, sort_keys=True) + "\n").encode("utf-8")
    return report, payload, csv_bytes(ranks), csv_bytes(curves)


def plot_curves(curves: bytes, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(io.BytesIO(curves))
    wanted = [
        ("persistence", "latest risk (identity)", "black"),
        ("latest_risk_model", "latest-risk model", "0.55"),
        ("snapshot_model", "snapshot", "tab:blue"),
        ("unordered_history", "unordered history", "tab:orange"),
        ("ordered_history", "ordered history", "tab:red"),
        ("sequence_model", "sequence", "tab:green"),
        ("cadence_only", "cadence only", "tab:purple"),
    ]
    figure, axes = plt.subplots(figsize=(7, 5))
    for name, label, colour in wanted:
        block = frame[frame["procedure"] == name]
        axes.step(block["recall"], block["precision"], where="pre", label=label, color=colour)
    axes.set_xlabel("recall of final high-risk events")
    axes.set_ylabel("precision")
    axes.set_title("Development, pooled outer predictions (retrospective)")
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write_report(records, variants, selections, cascade_sources, pool):
    _, payload, ranks, curves = build_report(records, variants, selections, cascade_sources, pool)
    OUTPUT.write_bytes(payload)
    (ARTIFACTS / "positive_ranks.csv").write_bytes(ranks)
    (ARTIFACTS / "pr_curves.csv").write_bytes(curves)
    plot_curves(curves, ARTIFACTS / "pr_curves.png")
    print_digests()


def print_digests():
    for path in (
        OUTPUT,
        ARTIFACTS / "predictions.csv.gz",
        ARTIFACTS / "variants.csv.gz",
        ARTIFACTS / "positive_ranks.csv",
        ARTIFACTS / "pr_curves.csv",
    ):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(ROOT).as_posix())


def save_arrays(records, variants, selections, cascade_sources):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    write_gzip(ARTIFACTS / "predictions.csv.gz", csv_bytes(P.records_frame(records)))
    write_gzip(ARTIFACTS / "variants.csv.gz", csv_bytes(P.records_frame(variants)))
    meta = {"cascade_sources_sha256": cascade_sources, "selections": selections}
    text = json.dumps(M.json_safe(meta), indent=1, sort_keys=True) + "\n"
    (ARTIFACTS / "selections.json").write_bytes(text.encode("utf-8"))


def load_arrays():
    meta = json.loads((ARTIFACTS / "selections.json").read_text(encoding="utf-8"))
    return (
        read_records(ARTIFACTS / "predictions.csv.gz"),
        read_records(ARTIFACTS / "variants.csv.gz"),
        meta["selections"],
        meta["cascade_sources_sha256"],
    )


def local(pool):
    started = time.time()
    records, selections = reference_records()
    variants, seconds = [], {}
    all_jobs = jobs(H.load_config())
    for job, result in zip(all_jobs, pool.map(run_job, all_jobs), strict=True):
        records += result[0]
        variants += result[1]
        selections |= result[2]
        name = job[0] if job[1] is None else f"ordered_shuffled_s{job[1]}"
        seconds[name] = round(result[3], 1)
        print(f"fitted {name} in {result[3]:.0f} s", flush=True)
    cascade, sources = cascade_records()
    records += cascade
    save_arrays(records, variants, selections, sources)
    save_labels()
    fitted = time.time() - started
    # Read the arrays back, so that the report is exactly what --check will replay.
    write_report(*load_arrays(), pool)
    total = time.time() - started
    runtime = {"fit_seconds": round(fitted, 1), "total_seconds": round(total, 1), "jobs": seconds}
    (ARTIFACTS / "runtime.json").write_text(json.dumps(runtime, indent=1) + "\n", "utf-8")
    print(f"total {total:.0f} s")


def score(pool):
    """Rescore the saved predictions, replacing the cascade by what is on disk now."""
    records, variants, selections, _ = load_arrays()
    records = [r for r in records if r.procedure != "tuned_cascade"]
    cascade, sources = cascade_records()
    records += cascade
    save_arrays(records, variants, selections, sources)
    write_report(*load_arrays(), pool)


def check(pool) -> int:
    _, payload, ranks, curves = build_report(*load_arrays(), pool)
    failures = [
        path.name
        for path, expected in (
            (ARTIFACTS / "positive_ranks.csv", ranks),
            (ARTIFACTS / "pr_curves.csv", curves),
        )
        if not path.is_file() or path.read_bytes() != expected
    ]
    print(f"replayed {OUTPUT.name} sha256 {hashlib.sha256(payload).hexdigest()}")
    print_digests()
    agrees, how = False, "missing"
    if OUTPUT.is_file():
        agrees, how = prov.replay_difference(OUTPUT.read_bytes(), payload)
    print(f"{OUTPUT.name}: {how}")
    if not agrees:
        failures.insert(0, OUTPUT.name)
    print("MISMATCH: " + ", ".join(failures) if failures else "check passed")
    return 1 if failures else 0


def benchmark():
    """One outer fold of every family, without reading any test outcome."""
    development, _ = data()
    folds = P.id_block_folds(development.event_ids)
    train_ids = np.setdiff1d(development.event_ids, folds[0])
    train = P.make_partition(development, train_ids, 0)
    test = [development.histories[i] for i in development.positions(folds[0])]
    for family in FAMILIES:
        started = time.time()
        with P.official_labels_forbidden():
            fitted = H.HistoryCandidate(family).fit(train, 42)
            fitted.predict(test)
        print(
            f"{family}: {time.time() - started:.1f} s, {fitted.info['n_features']} features, "
            f"{fitted.selected_config_id}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("local", "check", "score", "benchmark"):
        mode.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
        return 0
    with ProcessPoolExecutor(WORKERS) as pool:
        if args.check:
            return check(pool)
        (local if args.local else score)(pool)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
