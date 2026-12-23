"""Round 4 WP6: paired inference, influence, transport and prevalence (``docs/R4_INFERENCE.md``).

    .venv/r2/Scripts/python scripts/r4_inference.py --local   # needs data/raw
    .venv/r2/Scripts/python scripts/r4_inference.py --check   # replay byte for byte, no raw data

``--local`` loads the raw files once to save the labels and the cross-fitted domain scores under
``ml/artifacts/r4/inference/``; the three reports are then built from saved arrays only, so
``--check`` rebuilds them without ``data/raw``. No forecasting model is fitted here: every
prediction is read from the packages that made it. The study is retrospective.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

# One thread, so that floating-point sums are added in the same order on every run.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import r4_cascade as C  # noqa: E402
import r4_data  # noqa: E402
import r4_inference as I  # noqa: E402
import r4_metrics as M  # noqa: E402
import r4_protocol as P  # noqa: E402
import r4_shift as S  # noqa: E402
from scipy.stats import beta  # noqa: E402

# Read statically by the round 4 runner (docs/R4_REPRODUCTION.md).
R4_PACKAGE = {"after": ["cascade", "history"]}

ARTIFACTS = ROOT / "ml/artifacts"
OUT = ARTIFACTS / "r4/inference"
CASCADE_DIR = ARTIFACTS / "r4/cascade"
HISTORY_DIR = ARTIFACTS / "r4/history"
REPORTS = ROOT / "experiments/r4"
POPULATIONS = ("development", "official")
SHUFFLES = tuple(f"ordered_shuffled_s{s}" for s in (11, 12, 13))
STATUSES = ("supported", "inconclusive", "contradicted", "exploratory")
MATCH_TOLERANCE = 1e-8

# (id, population, challenger, comparator, metric). H1 to H3 are the prespecified family.
PRIMARY = (
    ("H1", "development", "tuned_cascade", "persistence", "esa_loss"),
    ("H2", "development", "ordered_history", "tuned_cascade", "esa_loss"),
    ("H3", "development", "history_ranking", "persistence", "high_risk_found"),
)
SECONDARY = (
    ("dev_promotion", "development", "threshold_promotion", "persistence", "esa_loss"),
    ("dev_order_vs_unordered", "development", "ordered_history", "unordered_history", "esa_loss"),
    *((f"dev_{name}", "development", "ordered_history", name, "esa_loss") for name in SHUFFLES),
    ("official_cascade", "official", "tuned_cascade", "persistence", "esa_loss"),
    ("official_history_loss", "official", "ordered_history", "tuned_cascade", "esa_loss"),
    ("official_history_ranking", "official", "history_ranking", "persistence", "high_risk_found"),
    ("official_snapshot_ranking", "official", "snapshot_model", "persistence", "high_risk_found"),
)
FAVOURABLE = {"esa_loss": -1, "high_risk_found": 1}


def require(condition, message):
    if not condition:
        raise SystemExit(f"r4_inference: FAILED: {message}")


# Bytes and digests.


def write_npz(path: Path, arrays: dict) -> None:
    """A zip of .npy members with fixed timestamps, so the same arrays give the same bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, member.getvalue())
    path.write_bytes(buffer.getvalue())


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def array_digest(path: Path) -> str:
    """Over names, types, shapes and contents, not the archive bytes."""
    total = hashlib.sha256()
    for name, value in sorted(read_npz(path).items()):
        total.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
        total.update(np.ascontiguousarray(value).tobytes())
    return total.hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rounded(value):
    """Ten significant digits, numpy types to Python, non-finite floats as strings."""
    if isinstance(value, dict):
        return {str(k): rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [rounded(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return float(f"{value:.10g}") if np.isfinite(value) else str(value)
    return value


def payload(report: dict) -> bytes:
    return (json.dumps(rounded(report), indent=1, sort_keys=True) + "\n").encode("utf-8")


# Saved predictions.


def load_predictions() -> dict:
    """Arrays per population and procedure, rows in ascending event ID."""
    history = pd.read_csv(
        HISTORY_DIR / "predictions.csv.gz",
        float_precision="round_trip",
        dtype={"selected_config_id": str},
    )
    data = {}
    for population in POPULATIONS:
        frames = {
            "cascade": P.records_frame(C.load_records(population)),
            "history": history[history["population"] == population],
        }
        out: dict = {"procedures": {}, "duplicates": {}}
        for source, frame in frames.items():
            for procedure, block in frame.groupby("procedure", sort=True):
                block = block.sort_values("event_id")
                ids = block["event_id"].to_numpy()
                require(np.unique(ids).size == ids.size, f"{procedure}: repeated event")
                if "event_id" not in out:
                    out["event_id"], out["fold"] = ids, block["outer_fold"].to_numpy()
                require(
                    np.array_equal(ids, out["event_id"])
                    and np.array_equal(block["outer_fold"].to_numpy(), out["fold"]),
                    f"{procedure} ({source}): events or folds differ",
                )
                arrays = {
                    "raw": block["raw_forecast"].to_numpy(dtype=float),
                    "challenge": block["challenge_forecast"].to_numpy(dtype=float),
                    "ranking": block["ranking_score"].to_numpy(dtype=float),
                }
                if procedure in out["procedures"]:
                    first = out["procedures"][procedure]
                    out["duplicates"][str(procedure)] = all(
                        np.array_equal(arrays[k], first[k]) for k in arrays
                    )
                else:
                    out["procedures"][str(procedure)] = arrays
        data[population] = out
    return data


def load_labels(data: dict) -> None:
    saved = read_npz(OUT / "labels.npz")
    for population in POPULATIONS:
        block = data[population]
        require(
            np.array_equal(saved[f"{population}_event_id"], block["event_id"]),
            f"saved labels and predictions list different {population} events",
        )
        block["y"] = saved[f"{population}_final_risk"]
        high = M.is_high(block["y"])
        block["pieces"] = {
            name: I.event_pieces(block["y"], arrays["challenge"])
            for name, arrays in block["procedures"].items()
        }
        block["high"] = high


def operands(block: dict, procedure: str, metric: str):
    if metric == "esa_loss":
        return block["pieces"][procedure]
    return block["procedures"][procedure]["ranking"]


# Preparation from the raw files (--local only).


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    development = r4_data.load_development()
    official = r4_data.load_official_histories()
    official_labels = r4_data.load_official_labels(purpose="evaluation")
    official = tuple(sorted(official, key=lambda h: h.event_id))
    histories = tuple(sorted(development.histories, key=lambda h: h.event_id))
    order = np.argsort(development.event_ids)
    labels = {
        "development_event_id": development.event_ids[order],
        "development_final_risk": development.labels.final_risk[order],
        "official_event_id": official_labels.event_id,
        "official_final_risk": official_labels.final_risk,
    }
    require(
        np.array_equal(official_labels.event_id, [h.event_id for h in official]),
        "official labels and histories differ",
    )
    # The saved predictions must have been made from these labels and these histories.
    for population, final, seen in (
        ("development", development.labels.final_risk, development.histories),
        ("official", None, None),
    ):
        meta = json.loads(str(read_npz(CASCADE_DIR / f"{population}.npz")["meta"]))
        if final is None:
            final, seen = official_labels.final_risk, r4_data.load_official_histories()
        require(
            meta["labels_sha256"] == P.content_digest(np.asarray(final).tolist()),
            f"{population}: labels differ from those the cascade scored",
        )
        require(
            meta["history_sha256"] == r4_data.history_digest(seen),
            f"{population}: histories differ from those the cascade used",
        )
    write_npz(OUT / "labels.npz", labels)

    source, target = S.predictor_table(histories), S.predictor_table(official)
    arrays = {
        "predictors": np.array(source.columns, dtype=str),
        "differences_json": np.array(
            json.dumps(rounded(S.standardized_differences(source, target)), sort_keys=True)
        ),
        "development_latest_risk": np.array([h.latest_risk for h in histories]),
        "official_latest_risk": np.array([h.latest_risk for h in official]),
        "development_n_messages": np.array([h.n_messages for h in histories], dtype=np.int64),
        "official_n_messages": np.array([h.n_messages for h in official], dtype=np.int64),
    }
    for model in S.MODELS:
        scores = S.cross_fitted_domain_scores(source.to_numpy(), target.to_numpy(), model)
        arrays[f"development_score_{model}"] = scores[: len(source)]
        arrays[f"official_score_{model}"] = scores[len(source) :]
        print(
            f"domain model {model}: AUC {S.auc(scores[: len(source)], scores[len(source) :]):.4f}"
        )
    write_npz(OUT / "transport.npz", arrays)


# Reconciliation with the packages' own reports.


class Ledger:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, quantity: str, recomputed, reported, source: str, tolerance=MATCH_TOLERANCE):
        a, b = np.asarray(rounded(recomputed)), np.asarray(rounded(reported))
        if a.dtype.kind in "US" or b.dtype.kind in "US":
            match = a.shape == b.shape and bool(np.all(a == b))
        else:
            match = a.shape == b.shape and bool(np.allclose(a, b, rtol=tolerance, atol=tolerance))
        self.rows.append(
            {
                "quantity": quantity,
                "recomputed": recomputed,
                "reported": reported,
                "source": source,
                "match": match,
            }
        )
        return match

    @property
    def mismatches(self) -> list[dict]:
        return [row for row in self.rows if not row["match"]]


def reconcile_levels(data: dict, ledger: Ledger) -> None:
    cascade = read_json(REPORTS / "cascade.json")
    history = read_json(REPORTS / "history.json")
    protocol = P.load_protocol()
    for population in POPULATIONS:
        block = data[population]
        for name in sorted(block["procedures"]):
            loss = I.loss_summary(block["pieces"][name])
            score = block["procedures"][name]["ranking"]
            found = float(np.sum(I.review_probability(score, block["fold"]) * block["high"]))
            if name in cascade[population]["procedures"]:
                recorded = cascade[population]["procedures"][name]
                ledger.add(
                    f"{population} {name} loss", loss["esa_loss"], recorded["esa_loss"], "cascade"
                )
            if name in history["summaries"][population]:
                recorded = history["summaries"][population][name]
                ledger.add(
                    f"{population} {name} loss", loss["esa_loss"], recorded["esa_loss"], "history"
                )
                ledger.add(
                    f"{population} {name} found at 5%",
                    found,
                    recorded["review"]["0.05"]["found"],
                    "history",
                )
        for name, same in sorted(block["duplicates"].items()):
            ledger.add(
                f"{population} {name}: history copy equals cascade arrays", same, True, "history"
            )
    for population in POPULATIONS:
        key = f"{population}_persistence_esa_loss_3dp"
        value = I.loss_summary(data[population]["pieces"]["persistence"])["esa_loss"]
        ledger.add(
            f"{population} persistence loss (3 dp)",
            round(value, 3),
            protocol["reference_checks"][key],
            "protocol",
        )


def reported_contrast(population, challenger, comparator, metric) -> list[tuple[str, dict]]:
    """The same contrast as the packages recorded it: estimate, interval and p-value."""
    out = []
    cascade = read_json(REPORTS / "cascade.json")
    if comparator == "persistence" and metric == "esa_loss":
        procedures = cascade[population]["procedures"]
        if challenger in procedures:
            recorded = procedures[challenger]["contrast_vs_persistence"]
            out.append(("cascade", {"estimate": recorded["estimate"], **recorded["stratified"]}))
    for row in read_json(REPORTS / "history.json")["contrasts"]:
        same = (
            row["population"] == population
            and row["challenger"] == challenger
            and row["comparator"] == comparator
            and row["metric"] == metric
            and row["budget"] == M.REVIEW_BUDGET
        )
        if same:
            out.append(("history", {"estimate": row["estimate"], **row["stratified"]}))
            break
    return out


# Paired inference.


def contrast_report(data, entry, ledger) -> dict:
    key, population, challenger, comparator, metric = entry
    block = data[population]
    a = operands(block, challenger, metric)
    b = operands(block, comparator, metric)
    result = I.paired(block["y"], block["fold"], a, b, metric)
    for source, recorded in reported_contrast(population, challenger, comparator, metric):
        ledger.add(f"{key} estimate", result["estimate"], recorded["estimate"], source)
        ledger.add(f"{key} interval", result["stratified"]["ci"], recorded["ci"], source)
        ledger.add(f"{key} p-value", result["stratified"]["p_value"], recorded["p_value"], source)
    levels = {}
    for role, name in (("challenger", challenger), ("comparator", comparator)):
        if metric == "esa_loss":
            levels[role] = I.loss_summary(block["pieces"][name])["esa_loss"]
        else:
            score = block["procedures"][name]["ranking"]
            chance = I.review_probability(score, block["fold"])
            levels[role] = float(np.sum(chance * block["high"]))
    out = {
        "population": population,
        "challenger": challenger,
        "comparator": comparator,
        "events": int(block["y"].size),
        "positives": int(block["high"].sum()),
        "levels": levels,
        **result,
    }
    if metric == "high_risk_found":
        out["tie_range"] = {
            role: tie_range(block, name)
            for role, name in (("challenger", challenger), ("comparator", comparator))
        }
    return out


def tie_range(block: dict, name: str) -> dict[str, float]:
    """Fewest and most high events the budget can find under any tie-breaking order."""
    score, fold, high = block["procedures"][name]["ranking"], block["fold"], block["high"]
    low = top = 0
    for f in np.unique(fold):
        where = fold == f
        s, h = score[where], high[where]
        quota = int(M.review_count(s.size))
        cut = np.sort(s)[::-1][quota - 1]
        sure = int(h[s > cut].sum())
        slots = quota - int((s > cut).sum())
        tied, positives = int((s == cut).sum()), int(h[s == cut].sum())
        low += sure + max(0, slots - (tied - positives))
        top += sure + min(slots, positives)
    return {"fewest": low, "most": top}


def hypothesis_status(metric, estimate, ci, p_holm, alpha) -> str:
    sign = FAVOURABLE[metric]
    if sign * estimate > 0 and p_holm <= alpha:
        return "supported"
    if ci is not None and max(sign * ci[0], sign * ci[1]) < 0:
        return "contradicted"
    return "inconclusive"


def primary_report(data, ledger) -> tuple[dict, dict]:
    protocol = P.load_protocol()
    alpha = protocol["multiplicity"]["alpha"]
    effects = protocol["practical_effects"]
    results = {entry[0]: contrast_report(data, entry, ledger) for entry in PRIMARY}
    families = {
        stream: M.holm({k: v[stream]["p_value"] for k, v in results.items()}, alpha)
        for stream in ("stratified", "unstratified", "independent_stream")
    }
    for key, result in results.items():
        metric = result["metric"]
        practical = effects[
            "esa_loss_absolute" if metric == "esa_loss" else "high_risk_events_found"
        ]
        adjusted = families["stratified"][key]["p_holm"]
        result["p_holm"] = adjusted
        result["p_holm_unstratified"] = families["unstratified"][key]["p_holm"]
        result["p_holm_independent_stream"] = families["independent_stream"][key]["p_holm"]
        result["favourable_direction"] = bool(FAVOURABLE[metric] * result["estimate"] > 0)
        result["practically_relevant"] = bool(FAVOURABLE[metric] * result["estimate"] >= practical)
        result["status"] = hypothesis_status(
            metric, result["estimate"], result["stratified"]["ci"], adjusted, alpha
        )
    cascade = read_json(REPORTS / "cascade.json")["h1"]
    history = read_json(REPORTS / "history.json")["verdicts"]
    ledger.add("H1 verdict estimate", results["H1"]["estimate"], cascade["estimate"], "cascade")
    ledger.add(
        "H1 verdict p", results["H1"]["stratified"]["p_value"], cascade["p_value"], "cascade"
    )
    for key in ("H2", "H3"):
        ledger.add(
            f"{key} verdict estimate", results[key]["estimate"], history[key]["estimate"], "history"
        )
        ledger.add(
            f"{key} verdict p",
            results[key]["stratified"]["p_value"],
            history[key]["p_unadjusted"],
            "history",
        )
    return results, families


# Variation from fitting and selection.


def variation_report(data, primary, ledger) -> dict:
    saved = read_npz(CASCADE_DIR / "development.npz")
    procedures = saved["procedures"].tolist()
    partitions = I.partition_variation(saved["repeat_sums"], procedures)
    recorded = read_json(REPORTS / "cascade.json")["repeated_partitions"]["procedures"]
    for name, row in partitions.items():
        ledger.add(
            f"repeated partitions {name} losses",
            row["loss_by_partition"],
            recorded[name]["pooled_loss"],
            "cascade",
        )
        row["distinct_rules_over_fits"] = len(
            set(saved["repeat_config"][:, procedures.index(name)].ravel().tolist())
        )
    primary_cascade = partitions["tuned_cascade"]
    promotion_rules = Counter(
        saved["repeat_config"][:, procedures.index("threshold_promotion")].ravel().tolist()
    )
    selections = read_json(HISTORY_DIR / "selections.json")["selections"]
    chosen = [
        {
            "outer_fold": info["outer_fold"],
            **{k: info["forecast"]["all"][k] for k in ("learner", "severity", "rate")},
            "ranking_learner": info["ranking"]["all"],
        }
        for info in selections["ordered_history"]
    ]
    block = data["development"]
    history_frame = pd.read_csv(HISTORY_DIR / "variants.csv.gz", float_precision="round_trip")
    specification = {}
    for kind in ("logistic", "hgb"):
        rows = history_frame[
            (history_frame["procedure"] == f"ordered_history__{kind}")
            & (history_frame["population"] == "development")
        ].sort_values("event_id")
        require(
            np.array_equal(rows["event_id"].to_numpy(), block["event_id"]),
            "variant predictions list different events",
        )
        pieces = I.event_pieces(block["y"], rows["challenge_forecast"].to_numpy())
        score = rows["ranking_score"].to_numpy()
        specification[kind] = {
            "H2_estimate": I.loss_delta(pieces, block["pieces"]["tuned_cascade"]),
            "H3_estimate": I.found_delta(
                score,
                block["procedures"]["persistence"]["ranking"],
                block["high"].astype(float),
                block["fold"],
            ),
        }
    ordered = I.loss_summary(block["pieces"]["ordered_history"])["esa_loss"]
    persistence = I.loss_summary(block["pieces"]["persistence"])["esa_loss"]
    return {
        "note": "Conditional uncertainty resamples events with every fit held fixed. Partition "
        "variation refits and reselects on other outer splits of the same events. They measure "
        "different things, are not added, and neither covers a new draw of training data.",
        "conditional_sd": {k: v["stratified"]["sd_finite_draws"] for k, v in primary.items()},
        "H1_partitions": {
            **{k: v for k, v in primary_cascade.items() if k != "loss_by_partition"},
            "sd_partition_over_sd_conditional": primary_cascade["sd_delta"]
            / primary["H1"]["stratified"]["sd_finite_draws"],
        },
        "cascade_partitions": partitions,
        "threshold_promotion_most_selected": promotion_rules.most_common(1)[0],
        "H2_comparator_only_range": {
            "note": "Ordered history stays on the five ID blocks while the cascade loss comes "
            "from the 20 partitions. This is not a paired contrast; it shows the comparator "
            "alone can move the H2 estimate across zero.",
            "min": ordered - persistence - primary_cascade["max_delta"],
            "max": ordered - persistence - primary_cascade["min_delta"],
        },
        "selection_across_outer_folds": {
            "tuned_cascade": saved["fold_config"][procedures.index("tuned_cascade")].tolist(),
            "ordered_history": chosen,
        },
        "specification_sensitivity_ordered_history": specification,
        "missing": [
            "No repeated-partition fits of ordered_history or history_ranking were recorded, so "
            "fitting variation of H2 and H3 is not estimated.",
            "Per-event predictions of the cascade's repeated partitions were not saved (only "
            "sufficient statistics), so no paired bootstrap per partition is possible.",
            "No run resamples the training data, so intervals omit refit variation and are "
            "likely too narrow as statements about the procedure.",
        ],
    }


# Influence.


def drivers(block: dict, entry) -> tuple[dict, np.ndarray, np.ndarray]:
    """Positives whose contribution differs, and the events that may be removed."""
    _, _, challenger, comparator, metric = entry
    positives = np.flatnonzero(block["high"])
    if metric == "esa_loss":
        a, b = block["pieces"][challenger], block["pieces"][comparator]
        changed = I.changed_calls(block["y"], a, b)
        driving = np.unique(
            np.concatenate(
                [
                    changed[k]
                    for k in (
                        "true_positive_gained",
                        "true_positive_lost",
                        "positives_with_changed_error",
                    )
                ]
            )
        )
        negatives = np.concatenate(
            [changed["false_positive_added"], changed["false_positive_removed"]]
        )
        counts = {k: int(v.size) for k, v in changed.items()}
        candidates = np.union1d(positives, negatives)
    else:
        first = I.review_probability(block["procedures"][challenger]["ranking"], block["fold"])
        second = I.review_probability(block["procedures"][comparator]["ranking"], block["fold"])
        gap = (first - second) * block["high"]
        driving = np.flatnonzero(np.abs(gap) > I.TOL)
        counts = {
            "positives_favouring_challenger": int((gap > I.TOL).sum()),
            "positives_favouring_comparator": int((gap < -I.TOL).sum()),
            "review_set_events_that_differ_expected": float(np.abs(first - second).sum() / 2),
        }
        candidates = positives
    return counts, driving, candidates


def influence_report(data, entry) -> dict:
    key, population, challenger, comparator, metric = entry
    block = data[population]
    a, b = operands(block, challenger, metric), operands(block, comparator, metric)
    positive = block["high"].astype(float)
    positives = np.flatnonzero(block["high"])
    counts, driving, candidates = drivers(block, entry)
    if metric == "esa_loss":
        estimate = I.loss_delta(a, b)
        loo = I.leave_one_out_loss(a, b, positives)
        blocks = {}
        for f in np.unique(block["fold"]):
            keep = (block["fold"] != f).astype(float)
            blocks[int(f)] = I.loss_delta(a, b, keep)
    else:
        estimate = I.found_delta(a, b, positive, block["fold"])
        loo = I.leave_one_out_found(a, b, positive, block["fold"], positives)
        blocks = {}
        for f in np.unique(block["fold"]):
            keep = (block["fold"] != f).astype(float)
            blocks[int(f)] = I.found_delta(a, b, positive, block["fold"], weights=keep)
    sign = np.sign(estimate)
    flips = positives[(loo * sign <= I.TOL)] if sign else np.array([], dtype=np.int64)
    search = I.minimum_removals(a, b, metric, candidates, block["fold"], positive)
    removed = search.pop("removed")

    def describe(i):
        return {
            "event_id": int(block["event_id"][i]),
            "outer_fold": int(block["fold"][i]),
            "final_risk": float(block["y"][i]),
            "latest_risk": float(block["procedures"]["persistence"]["raw"][i]),
            "challenger_forecast": float(block["procedures"][challenger]["challenge"][i]),
            "comparator_forecast": float(block["procedures"][comparator]["challenge"][i]),
        }

    return {
        "population": population,
        "challenger": challenger,
        "comparator": comparator,
        "metric": metric,
        "estimate": estimate,
        "positives": int(positives.size),
        "positives_driving": int(driving.size),
        "driving_events": [describe(i) for i in driving],
        "changed": counts,
        "leave_one_positive_out": {
            "min": float(np.min(loo)),
            "max": float(np.max(loo)),
            "largest_absolute_shift": float(np.max(np.abs(loo - estimate))),
            "removals_that_end_the_sign": int(flips.size),
            "events_that_end_the_sign": [int(block["event_id"][i]) for i in flips],
        },
        "leave_one_block_out": blocks,
        "minimum_removals": {
            **search,
            "removed_events": [int(block["event_id"][i]) for i in removed],
            "removed_positives": int(block["high"][removed].sum()) if removed else 0,
            "candidate_set": "positives and events with a changed call"
            if metric == "esa_loss"
            else "positives",
        },
    }


# Earlier rounds, rechecked from their saved arrays.


def bootstrap_mean(values: np.ndarray, draws: int = 10_000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [
            values[rng.integers(0, values.size, (500, values.size))].mean(axis=1)
            for _ in range(draws // 500)
        ]
    )
    return [float(np.quantile(means, q)) for q in (0.025, 0.975)]


def clopper_pearson(k: int, n: int) -> list[float]:
    low = float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0
    high = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return [low, high]


def earlier_round_checks(ledger: Ledger) -> dict:
    out: dict = {}
    fmts = ARTIFACTS / "fmts_review"
    strata = read_json(fmts / "paired_strata.json")
    report = read_json(fmts / "esa_seed42.json")
    for split in ("test", "official"):
        z = read_npz(fmts / f"esa_seed42_{split}_predictions.npz")
        y = z["y"]
        high = M.is_high(y)
        base = I.event_pieces(y, z["persistence"])
        guarded = I.event_pieces(y, z["decision_hurdle"])
        nonfloor = y != -30
        gap = (np.abs(y - z["decision_hurdle"]) - np.abs(y - z["persistence"]))[nonfloor]
        recorded = strata[split]["decision_hurdle"]["mae_model_minus_persistence"]["nonfloor"]
        ledger.add(
            f"round 1 {split} non-floor MAE difference",
            float(gap.mean()),
            recorded["difference"],
            "paired_strata.json",
        )
        coverage = {}
        for model in ("persistence", "direct", "decision_hurdle"):
            category = np.where(
                y == -30,
                z[f"{model}_set_atom"],
                np.where(
                    high,
                    (y >= z[f"{model}_set_high_lo"]) & (y <= z[f"{model}_set_high_hi"]),
                    (y >= z[f"{model}_set_low_lo"]) & (y <= z[f"{model}_set_low_hi"]),
                ),
            )
            intervals = report["evaluations"][split]["intervals"][model]
            coverage[model] = {}
            for kind, covered in (
                ("marginal", z[f"{model}_marginal_covered"]),
                ("mondrian", category),
            ):
                k, n = int(covered[high].sum()), int(high.sum())
                ledger.add(
                    f"round 1 {split} {model} {kind} high-risk sets covering",
                    k,
                    intervals["coverage"]["high"][kind]["covered"],
                    "esa_seed42.json",
                )
                coverage[model][kind] = {
                    "covered": k,
                    "high_events": n,
                    "coverage": k / n,
                    "clopper_pearson95": clopper_pearson(k, n),
                }
            coverage[model]["calibration_events_by_category"] = {
                name: intervals["category_quantiles"][str(g)]["n"]
                for g, name in enumerate(("floor", "nonfloor_low", "high"))
            }
        out[split] = {
            "events": int(y.size),
            "positives": int(high.sum()),
            "persistence_loss": float(I.pieces_loss(base.sum(0))),
            "guarded_loss": float(I.pieces_loss(guarded.sum(0))),
            "high_calls_that_differ": int(
                np.sum((z["decision_hurdle"] >= -6) != (z["persistence"] >= -6))
            ),
            "nonfloor_events": int(nonfloor.sum()),
            "nonfloor_mae_persistence": float(np.abs(y - z["persistence"])[nonfloor].mean()),
            "nonfloor_mae_guarded": float(np.abs(y - z["decision_hurdle"])[nonfloor].mean()),
            "nonfloor_mae_difference": float(gap.mean()),
            "nonfloor_mae_difference_ci": bootstrap_mean(gap),
            "recorded_ci": recorded["ci95"],
            "high_risk_coverage": coverage,
        }
    ledger.add(
        "round 1 official persistence loss (3 dp)",
        round(out["official"]["persistence_loss"], 3),
        0.694,
        "README",
    )

    ensemble = read_npz(ARTIFACTS / "ensemble/esa_seed42.npz")
    y = ensemble["official_y"]
    base = float(I.pieces_loss(I.event_pieces(y, ensemble["official_risk"]).sum(0)))
    losses = np.array(
        [I.pieces_loss(I.event_pieces(y, row).sum(0)) for row in ensemble["official_selected"]]
    )
    mean_loss = float(
        I.pieces_loss(I.event_pieces(y, ensemble["official_selected"].mean(axis=0)).sum(0))
    )
    counts = {
        "better": int((losses < base - I.TOL).sum()),
        "tied": int((np.abs(losses - base) <= I.TOL).sum()),
        "worse": int((losses > base + I.TOL).sum()),
    }
    ledger.add(
        "round 2 seeds better/tied/worse than persistence",
        list(counts.values()),
        [2, 7, 11],
        "README",
    )
    ledger.add("round 2 20-seed ensemble loss equals persistence", mean_loss, base, "README")
    out["ensemble"] = {
        "seeds": int(losses.size),
        "positives": int(M.is_high(y).sum()),
        **counts,
        "persistence_loss": base,
        "ensemble_loss": mean_loss,
        "note": "One set of official events scored once per seed; seeds are not extra events.",
    }

    parts = []
    for rotation in range(5):
        z = read_npz(ARTIFACTS / f"selector/id_rotation{rotation}.npz")
        test = z["part"] == 2
        parts.append(
            {
                **{k: z[k][test] for k in ("event_id", "y", "persistence", "guarded")},
                "fold": np.full(int(test.sum()), rotation),
            }
        )
    joined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    require(np.unique(joined["event_id"]).size == joined["event_id"].size, "selector events repeat")
    y, fold = joined["y"], joined["fold"]
    a, b = I.event_pieces(y, joined["guarded"]), I.event_pieces(y, joined["persistence"])
    first, second = I.loss_summary(a), I.loss_summary(b)
    ledger.add(
        "round 2 ID-block guarded and persistence loss (3 dp)",
        [round(first["esa_loss"], 3), round(second["esa_loss"], 3)],
        [1.135, 0.804],
        "README",
    )
    ledger.add(
        "round 2 ID-block high events called", [first["tp"], second["tp"]], [39, 47], "README"
    )
    entry = ("round2_guarded", "development", "guarded", "persistence", "esa_loss")
    block = {
        "y": y,
        "fold": fold,
        "high": M.is_high(y),
        "event_id": joined["event_id"],
        "pieces": {"guarded": a, "persistence": b},
        "procedures": {
            name: {"raw": joined[name], "challenge": M.clip_challenge(joined[name])}
            for name in ("guarded", "persistence")
        },
    }
    out["selector_id_blocks"] = {
        "events": int(y.size),
        "positives": int(M.is_high(y).sum()),
        "guarded": first,
        "persistence": second,
        "contrast": I.paired(y, fold, a, b, "esa_loss"),
        "influence": influence_report({"development": block}, entry),
    }

    tail = read_json(REPORTS.parent / "rt3_analyses.json")["tail_calibration"]
    cross = tail["by_policy"]["guarded"]["cross_conformal_seed42"]
    out["recorded_not_rechecked"] = {
        "cross_conformal_official_high_coverage": cross["coverage"]["high"],
        "high_set_width_mean": cross["high_set_width_mean_on_high_events"],
        "reason": "The per-event arrays of this analysis are not tracked in the repository.",
    }
    return out


# Calibration evidence.


def calibration_report(data, earlier) -> dict:
    probabilities = {
        population: I.probability_calibration(
            data[population]["y"],
            data[population]["procedures"]["history_ranking"]["ranking"],
        )
        for population in POPULATIONS
    }
    coverage = {split: earlier[split]["high_risk_coverage"] for split in ("test", "official")}
    return {
        "rule": "Two kinds of evidence are kept apart. (1) Split conformal: a finite-sample "
        "coverage guarantee, averaged over calibration draws, for test events exchangeable with "
        "a calibration set that no fit used; class-conditional sets need that within each "
        "class. (2) Pooled out-of-fold calibration or cross-conformal pooling: an empirical "
        "description; it carries no split-conformal guarantee.",
        "evidence": [
            {
                "item": "round 4 ordered-history probabilities",
                "type": "pooled out-of-fold, empirical",
                "guarantee": "none",
                "values": probabilities,
            },
            {
                "item": "round 1 split-conformal sets, local test",
                "type": "split conformal",
                "guarantee": "holds in expectation under exchangeability of calibration and test "
                "events (a random split of one release); the realised coverage of one split is "
                "not guaranteed, and the split was examined repeatedly",
                "values": coverage["test"],
            },
            {
                "item": "round 1 split-conformal sets, official test",
                "type": "split conformal calibrated on development, applied to another sample",
                "guarantee": "no marginal guarantee: the share of high events differs between the "
                "populations. A class-conditional guarantee would need exchangeability within "
                "each class, which is not established. Coverage there is an observation",
                "values": coverage["official"],
            },
            {
                "item": "round 3 cross-conformal sets pooling 66 development high events",
                "type": "cross-conformal",
                "guarantee": "no split-conformal guarantee; recorded value, not re-derived",
                "values": earlier["recorded_not_rechecked"],
            },
        ],
    }


# Transport and prevalence.


def shift_report(data) -> dict:
    z = read_npz(OUT / "transport.npz")
    differences = json.loads(str(z["differences_json"]))
    ranked = sorted(differences, key=lambda r: (-abs(r["rank_smd"]), r["predictor"]))

    def latest(population):
        v = z[f"{population}_latest_risk"]
        return {
            "events": int(v.size),
            "share_at_floor": float((v == -30).mean()),
            "share_at_least_minus_6": float((v >= -6).mean()),
            "quartiles": [float(np.quantile(v, q)) for q in (0.25, 0.5, 0.75)],
            "mean_messages": float(z[f"{population}_n_messages"].mean()),
            "positive_share": float(data[population]["high"].mean()),
        }

    models = {}
    for model in S.MODELS:
        source, target = z[f"development_score_{model}"], z[f"official_score_{model}"]
        models[model] = S.overlap(source, target)

    weighting = {}
    directions = {
        "development_reweighted_to_official": (
            "development",
            lambda m, cap: S.importance_weights(
                z[f"development_score_{m}"],
                z["development_score_logistic"].size,
                z["official_score_logistic"].size,
                cap,
            ),
        ),
        "official_reweighted_to_development": (
            "official",
            lambda m, cap: S.importance_weights(
                1 - z[f"official_score_{m}"],
                z["official_score_logistic"].size,
                z["development_score_logistic"].size,
                cap,
            ),
        ),
    }
    for direction, (population, make) in directions.items():
        block = data[population]
        rows = {}
        for key, _, challenger, comparator, metric in PRIMARY:
            a, b = operands(block, challenger, metric), operands(block, comparator, metric)
            args = (block["y"], block["fold"], a, b, metric)
            grid = []
            for model in S.MODELS:
                for cap in S.WEIGHT_CAPS:
                    w = make(model, cap)
                    grid.append(
                        {
                            "model": model,
                            "cap": "none" if cap is None else cap,
                            "estimate": S.weighted_estimate(*args, w),
                            "weighted_positive_share": float(w[block["high"]].sum() / w.sum()),
                            "effective_events": S.effective_size(w),
                            "effective_positives": S.effective_size(w[block["high"]]),
                            "largest_weight": float(w.max()),
                        }
                    )
            w = make(S.PRIMARY_MODEL, S.PRIMARY_CAP)
            rows[key] = {
                "contrast": "esa_loss difference" if metric == "esa_loss" else "recall difference",
                "unweighted_estimate": S.weighted_estimate(*args, np.ones(block["y"].size)),
                "primary": S.weighted_contrast(*args, w),
                "grid": grid,
            }
        weighting[direction] = rows

    prevalence = {}
    for population in POPULATIONS:
        block = data[population]
        observed = float(block["high"].mean())
        rows = []
        for value in sorted({*S.PREVALENCES, observed}):
            w = S.prevalence_weights(block["y"], value)
            row = {"prevalence": value, "observed": bool(value == observed), "contrasts": {}}
            row["procedures"] = {
                name: {
                    **{
                        k: v
                        for k, v in S.scenario_loss(
                            block["y"], block["pieces"][name], value
                        ).items()
                        if k in ("esa_loss", "recall", "precision", "f2", "mse_high")
                    },
                    "review_5pct": S.scenario_review(
                        block["y"], block["procedures"][name]["ranking"], block["fold"], value
                    ),
                }
                for name in ("persistence", "tuned_cascade", "ordered_history", "history_ranking")
            }
            for key, _, challenger, comparator, metric in PRIMARY:
                a, b = operands(block, challenger, metric), operands(block, comparator, metric)
                row["contrasts"][key] = S.weighted_contrast(
                    block["y"], block["fold"], a, b, metric, w, draws=2000
                )
            rows.append(row)
        prevalence[population] = rows

    return {
        "schema": 1,
        "status": "retrospective; exploratory sensitivity analyses outside the H1 to H3 family",
        "transport": {
            "predictors": int(z["predictors"].size),
            "predictor_names": z["predictors"].tolist(),
            "excluded": list(S.EXCLUDED),
            "cross_fitting_folds": S.FOLDS,
            "primary_model": S.PRIMARY_MODEL,
            "overlap": models,
            "standardized_differences": {
                "above_0.1": int(sum(abs(r["rank_smd"]) > 0.1 for r in differences)),
                "above_0.25": int(sum(abs(r["rank_smd"]) > 0.25 for r in differences)),
                "largest_rank_smd": ranked[:20],
                "all": differences,
            },
            "latest_message": {p: latest(p) for p in POPULATIONS},
            "outcome_and_latest_risk": {
                p: S.outcome_and_latest(z[f"{p}_latest_risk"], data[p]["y"]) for p in POPULATIONS
            },
            "weighting": {
                "rule": "density ratio from the domain classifier, truncated at the cap and "
                "normalised to mean one. This assumes P(outcome | predictors) is the same in "
                "both populations, which outcome_and_latest_risk does not support. Primary: "
                f"{S.PRIMARY_MODEL}, cap {S.PRIMARY_CAP:g}. Intervals hold the domain model and "
                "the weights fixed.",
                **weighting,
            },
            "limits": "Weighting addresses only predictor differences the classifier captures. "
            "The share ending high differs several-fold, far more than predictor weighting "
            "reproduces (see weighted_positive_share), while latest-risk behaviour within each "
            "outcome class is similar. That pattern is closer to label shift than to covariate "
            "shift; one predictor cannot establish either.",
        },
        "prevalence_scenario": {
            "label": "SCENARIO: class reweighting with within-class behaviour held as observed. "
            "Not an estimate for any real population, and the forecasting rules are not "
            "re-tuned to the assumed prevalence.",
            "prevalences": list(S.PREVALENCES),
            "bootstrap_draws": 2000,
            "populations": prevalence,
        },
    }


# Claim table.


def claim(cid, source, text, status, reproduced, evidence, drivers_of=None, note=None) -> dict:
    require(status in STATUSES, f"{cid}: unknown status")
    row = {
        "id": cid,
        "round": source,
        "claim": text,
        "status": status,
        "reproduced": reproduced,
        "evidence": evidence,
    }
    if drivers_of is not None:
        loo = drivers_of["leave_one_positive_out"]
        row["positives_driving"] = drivers_of["positives_driving"]
        row["positives"] = drivers_of["positives"]
        row["one_removal_ends_the_sign"] = loo["removals_that_end_the_sign"] > 0
        row["removals_to_end_the_sign"] = drivers_of["minimum_removals"]["removals"]
    if note:
        row["note"] = note
    return row


def claim_table(primary, secondary, influence, variation, earlier, shift, ledger) -> list[dict]:
    def reproduced(*prefixes):
        rows = [r for r in ledger.rows if r["quantity"].startswith(prefixes)]
        return all(r["match"] for r in rows) if rows else None

    def evidence(result):
        return {
            "estimate": result["estimate"],
            "ci": result["stratified"]["ci"],
            "p_value": result["stratified"]["p_value"],
            **({"p_holm": result["p_holm"]} if "p_holm" in result else {}),
        }

    def explore(cid, key, text, note=None):
        return claim(
            cid,
            "4",
            text,
            "exploratory",
            reproduced(f"{key} "),
            evidence(secondary[key]),
            influence[key],
            note,
        )

    texts = {
        "H1": "A tuned cascade lowers pooled ESA loss against persistence.",
        "H2": "An ordered-history model lowers pooled ESA loss against the tuned cascade.",
        "H3": "A history-aware ranking finds more high events than latest risk at 5% review.",
    }
    rows = [
        claim(
            key,
            "4",
            texts[key],
            primary[key]["status"],
            reproduced(f"{key} "),
            evidence(primary[key]),
            influence[key],
            "Prespecified, retrospective. Not supported is not evidence of equivalence.",
        )
        for key in texts
    ]
    rows += [
        explore(
            "R4-promotion",
            "dev_promotion",
            "The narrow threshold promotion lowers development loss against persistence.",
            "Picked out after seeing all families.",
        ),
        claim(
            "R4-chronology",
            "4",
            "Message order adds loss reduction over order-free history summaries.",
            "inconclusive",
            reproduced("dev_order_vs_unordered "),
            evidence(secondary["dev_order_vs_unordered"]),
            influence["dev_order_vs_unordered"],
        ),
    ]
    rows += [
        explore(
            f"R4-shuffle-{seed}",
            f"dev_ordered_shuffled_s{seed}",
            f"Shuffling earlier messages (seed {seed}) raises development loss.",
            "Negative control; it does not by itself show that order helps.",
        )
        for seed in (11, 12, 13)
    ]
    rows += [
        explore(
            "R4-official-cascade",
            "official_cascade",
            "The rule chosen on all development events lowers official loss.",
            "Secondary transfer check; below the practical effect of 0.03.",
        ),
        explore(
            "R4-official-history-loss",
            "official_history_loss",
            "Ordered history lowers official loss against the tuned cascade.",
        ),
        explore(
            "R4-official-ranking",
            "official_history_ranking",
            "History ranking finds more official high events than latest risk at 5% review.",
            "Unadjusted; H3 is defined on development. See the weighting and prevalence "
            "sensitivity in shift.json.",
        ),
    ]
    rows.append(
        claim(
            "R4-official-snapshot",
            "4",
            "Latest-message fields alone find more official high events than latest risk.",
            "exploratory",
            reproduced("official snapshot_model found", "official persistence found"),
            evidence(secondary["official_snapshot_ranking"]),
            influence["official_snapshot_ranking"],
        )
    )
    blocks = influence["H1"]["leave_one_block_out"]
    recorded = read_json(REPORTS / "cascade.json")["development"]["procedures"]["tuned_cascade"]
    ledger.add(
        "H1 leave-one-block-out",
        [blocks[f] for f in sorted(blocks)],
        [v for _, v in sorted(recorded["leave_one_block_out_delta"].items())],
        "cascade",
    )
    rows.append(
        claim(
            "R4-block",
            "4",
            "Leaving out any one outer block still leaves the tuned cascade worse.",
            "supported" if min(blocks.values()) > 0 else "contradicted",
            reproduced("H1 leave-one-block-out"),
            {"delta_without_block": blocks},
        )
    )
    most = variation["threshold_promotion_most_selected"]
    rows.append(
        claim(
            "R4-stability",
            "4",
            "The narrow promotion is chosen in 95 of 100 repeated-partition fits of its family.",
            "supported" if most[1] == 95 else "contradicted",
            reproduced("repeated partitions threshold_promotion"),
            {"rule": most[0], "fits": most[1]},
        )
    )

    official = earlier["official"]
    local = earlier["test"]
    ensemble = earlier["ensemble"]
    selector = earlier["selector_id_blocks"]
    rows += [
        claim(
            "E-tie",
            "1",
            "The shipped seed-42 guarded hurdle ties persistence on official ESA loss with "
            "identical high calls.",
            "supported"
            if official["high_calls_that_differ"] == 0
            and official["guarded_loss"] == official["persistence_loss"]
            else "contradicted",
            reproduced("round 1 official persistence loss"),
            {
                "guarded_loss": official["guarded_loss"],
                "persistence_loss": official["persistence_loss"],
                "high_calls_that_differ": official["high_calls_that_differ"],
                "positives": official["positives"],
            },
            note="A tie forced by the guard; it shows no decision value.",
        ),
        *(
            claim(
                f"E-mae-{split}",
                "1",
                f"The seed-42 guarded hurdle lowers non-floor MAE on the {split} events.",
                "exploratory",
                reproduced(f"round 1 {split} non-floor MAE"),
                {
                    "difference": block["nonfloor_mae_difference"],
                    "ci": block["nonfloor_mae_difference_ci"],
                    "nonfloor_events": block["nonfloor_events"],
                },
                note="Diagnostic below the high-risk threshold; depends on the fit and the atom "
                "mass.",
            )
            for split, block in (("test", local), ("official", official))
        ),
        claim(
            "E-seeds",
            "2",
            "Over 20 XGBoost seeds the guarded hurdle is better than persistence on official "
            "loss in 2, tied in 7 and worse in 11.",
            "supported" if reproduced("round 2 seeds") else "contradicted",
            reproduced("round 2 seeds"),
            {k: ensemble[k] for k in ("better", "tied", "worse", "positives")},
        ),
        claim(
            "E-ensemble",
            "2",
            "The 20-seed ensemble ties persistence on official loss.",
            "supported"
            if abs(ensemble["ensemble_loss"] - ensemble["persistence_loss"]) <= I.TOL
            else "contradicted",
            reproduced("round 2 20-seed ensemble"),
            {k: ensemble[k] for k in ("ensemble_loss", "persistence_loss", "positives")},
        ),
        claim(
            "E-blocks",
            "2",
            "Pooled over the ID blocks the guarded policy has a worse loss and recall than "
            "persistence (point estimates).",
            "supported" if reproduced("round 2 ID-block") else "contradicted",
            reproduced("round 2 ID-block"),
            {
                **evidence(selector["contrast"]),
                "high_called": [selector["guarded"]["tp"], selector["persistence"]["tp"]],
            },
            selector["influence"],
            "Descriptive; the interval of the loss difference is given separately.",
        ),
        claim(
            "E-coverage",
            "1",
            "Category-conditional conformal sets raise direct regression's official high-risk "
            "coverage from 24.0% to 93.3%.",
            "supported" if reproduced("round 1 official direct") else "contradicted",
            reproduced("round 1 official direct"),
            {
                kind: official["high_risk_coverage"]["direct"][kind]
                for kind in ("marginal", "mondrian")
            },
            note="An observed coverage, not a guarantee.",
        ),
        claim(
            "E-cross",
            "3",
            "Cross-conformal sets cover 138 of 150 official high events.",
            "exploratory",
            None,
            earlier["recorded_not_rechecked"],
            note="Not re-checked: arrays not tracked.",
        ),
    ]
    separation = shift["transport"]["overlap"][S.PRIMARY_MODEL]
    observed = shift["transport"]["outcome_and_latest_risk"]
    prevalence = {p: observed[p]["ended_high"] for p in POPULATIONS}
    disjoint = prevalence["development"]["ci95"][1] < prevalence["official"]["ci95"][0]
    rows.append(
        claim(
            "E-exchangeable",
            "4",
            "Development and official events are exchangeable draws from one population, so a "
            "marginal split-conformal guarantee carries over to the official test.",
            "contradicted" if disjoint else "inconclusive",
            None,
            {
                "share_ending_high": prevalence,
                "ended_high_given_latest_high": {
                    p: observed[p]["ended_high_given_latest_high"] for p in POPULATIONS
                },
                "domain_auc": separation["auc"],
                "domain_auc_ci": separation["auc_ci"],
            },
            note="A premise check added here, not a claim made by an earlier round. "
            "Class-conditional exchangeability is a separate question and is not decided.",
        )
    )
    return rows


# Assembly.


def input_digests() -> dict[str, str]:
    result = {}
    for population in POPULATIONS:
        path = CASCADE_DIR / f"{population}.npz"
        result[path.relative_to(ROOT).as_posix()] = array_digest(path)
    for name in ("predictions.csv.gz", "variants.csv.gz"):
        path = HISTORY_DIR / name
        result[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
            gzip.decompress(path.read_bytes())
        ).hexdigest()
    for name in ("labels.npz", "transport.npz"):
        result[(OUT / name).relative_to(ROOT).as_posix()] = array_digest(OUT / name)
    archives = [ARTIFACTS / "ensemble/esa_seed42.npz"]
    archives += [ARTIFACTS / f"selector/id_rotation{r}.npz" for r in range(5)]
    archives += [
        ARTIFACTS / f"fmts_review/esa_seed42_{s}_predictions.npz" for s in ("test", "official")
    ]
    for path in archives:
        result[path.relative_to(ROOT).as_posix()] = array_digest(path)
    return result


def build() -> dict[str, bytes]:
    data = load_predictions()
    load_labels(data)
    ledger = Ledger()
    reconcile_levels(data, ledger)
    primary, families = primary_report(data, ledger)
    print("primary contrasts done", flush=True)
    secondary = {entry[0]: contrast_report(data, entry, ledger) for entry in SECONDARY}
    print("secondary contrasts done", flush=True)
    variation = variation_report(data, primary, ledger)
    influence = {entry[0]: influence_report(data, entry) for entry in (*PRIMARY, *SECONDARY)}
    print("influence done", flush=True)
    earlier = earlier_round_checks(ledger)
    calibration = calibration_report(data, earlier)
    shift = shift_report(data)
    print("transport and prevalence done", flush=True)
    claims = claim_table(primary, secondary, influence, variation, earlier, shift, ledger)
    inference = {
        "schema": 1,
        "status": "retrospective; every evaluation label was examined in earlier rounds",
        "unit": "event; repeated predictions of an event are never counted as further events",
        "bootstrap": {
            "draws": 10_000,
            "seed": 42,
            "independent_stream_seed": 4242,
            "primary_strata": "outer block by outcome",
        },
        "protocol_sha256": P.content_digest(P.load_protocol()),
        "inputs_sha256": input_digests(),
        "primary": primary,
        "holm": families,
        "secondary_exploratory": secondary,
        "variation": variation,
        "calibration_audit": calibration,
        "earlier_rounds": earlier,
        "reconciliation": {
            "checked": len(ledger.rows),
            "mismatches": ledger.mismatches,
            "rows": ledger.rows,
        },
        "claims": claims,
    }
    influence_file = {
        "schema": 1,
        "status": "retrospective; diagnostic",
        "unit": "event",
        "max_exhaustive_removals": I.MAX_EXACT_REMOVALS,
        "contrasts": influence,
    }
    return {
        "inference.json": payload(inference),
        "influence.json": payload(influence_file),
        "shift.json": payload(shift),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true", help="save arrays from data/raw and report")
    mode.add_argument("--check", action="store_true", help="replay and compare byte for byte")
    args = parser.parse_args(argv)
    if args.local:
        prepare()
    for name in ("labels.npz", "transport.npz"):
        require((OUT / name).is_file(), f"{name} is missing; run --local first")
    reports = build()
    failed = []
    for name, content in reports.items():
        path = REPORTS / name
        if args.check:
            if not path.is_file() or path.read_bytes() != content:
                failed.append(name)
        else:
            path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        print(f"{'checked' if args.check else 'wrote'} experiments/r4/{name} sha256={digest}")
    for name in ("labels.npz", "transport.npz"):
        print(f"ml/artifacts/r4/inference/{name} sha256={file_digest(OUT / name)}")
    require(not failed, f"replay differs: {', '.join(failed)}")
    ledger = json.loads(reports["inference.json"])["reconciliation"]
    print(f"reconciliation: {ledger['checked']} checks, {len(ledger['mismatches'])} mismatches")
    for row in ledger["mismatches"]:
        print("  MISMATCH", row)


if __name__ == "__main__":
    main()
