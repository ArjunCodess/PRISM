"""Retrospective landmark forecasts before closest approach (round 4, WP4).

A landmark forecast at ``h`` hours sees the messages with ``time_to_tca >= h / 24`` and is
issued before its target, the final message of the event. Only the development archive is used.
Outer folds come from the whole cohort, so an event keeps its fold at every landmark.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import r4_cascade
import r4_data
import r4_history
import r4_metrics as M
import r4_protocol as P
from constants import FLOOR_EPS, NEGLIGIBLE_RISK
from ingest import load_esa_training, realistic_training_events
from sklearn.linear_model import LogisticRegression
from validate import validate_cdm_frame

CONFIG_PATH = P.ROOT / "experiments/r4/horizons_config.json"
THRESHOLD = M.HIGH_RISK_THRESHOLD


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_frame(raw_dir: Path = r4_data.RAW_DIR) -> pd.DataFrame:
    """The development message table, final messages included. No official file is read."""
    return validate_cdm_frame(realistic_training_events(load_esa_training(raw_dir)))


def landmark_populations(frame: pd.DataFrame, hours: Sequence[int]) -> dict[int, P.Population]:
    """One population per landmark, earliest landmark first."""
    result = {}
    for h in sorted(hours, reverse=True):
        population = r4_data.population_from_frame(frame, h / 24)
        check_issued_before_target(population)
        result[int(h)] = population
    return result


def check_issued_before_target(population: P.Population) -> None:
    """Every target must be reported after the landmark, and no input may be."""
    horizon = population.horizon_days
    if not (population.labels.target_time_to_tca < horizon).all():
        raise ValueError(f"a target was reported at or before the {horizon} day landmark")
    for history in population.histories:
        if history.time_to_tca[-1] < horizon:
            raise ValueError(f"event {history.event_id}: an input follows the landmark")


def cohort_folds(populations: dict[int, P.Population]) -> list[np.ndarray]:
    """Outer test blocks of the whole cohort (every event eligible at any landmark)."""
    every = np.unique(np.concatenate([p.event_ids for p in populations.values()]))
    return P.id_block_folds(every)


def folds_for(population: P.Population, folds: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [np.intersect1d(fold, population.event_ids) for fold in folds]


def call_values(latest: np.ndarray, called: np.ndarray) -> np.ndarray:
    """Forecast values of the compact model: the latest risk, moved across -6 if need be."""
    return np.where(
        called, np.maximum(latest, THRESHOLD), np.minimum(latest, M.CLIP_VALUE).astype(float)
    )


def latest_risks(histories: Sequence[P.EventHistory]) -> np.ndarray:
    return np.array([h.latest_risk for h in histories])


# Compact history model.

FEATURES = (
    "risk_gap",
    "latest_at_floor",
    "max_gap",
    "floor_share",
    "last_change",
    "slope_per_day",
    "log_n_messages",
    "message_age_days",
    "max_estimate_gap",
    "log_miss_distance",
)


def history_features(history: P.EventHistory) -> list[float]:
    risk, times = history.risk, history.time_to_tca
    floor = risk <= NEGLIGIBLE_RISK + FLOOR_EPS
    valid, valid_times = risk[~floor], times[~floor]
    change = slope = 0.0
    if risk.size > 1 and not floor[-1] and not floor[-2]:
        change = float(risk[-1] - risk[-2])
    if valid.size > 1:
        centred = valid_times - valid_times.mean()
        spread = float(centred @ centred)
        if spread > 0:  # time_to_tca falls towards closest approach, hence the sign
            slope = float(np.clip(-(centred @ (valid - valid.mean())) / spread, -10, 10))
    estimate = history.column("max_risk_estimate")[-1]
    miss = history.column("miss_distance")[-1]
    return [
        0.0 if floor[-1] else float(risk[-1] - THRESHOLD),
        float(floor[-1]),
        float(valid.max() - THRESHOLD) if valid.size else 0.0,
        float(floor.mean()),
        change,
        slope,
        float(np.log(risk.size)),
        float(times[-1] - history.horizon_days),
        float(np.maximum(estimate, NEGLIGIBLE_RISK) - THRESHOLD),
        float(np.log10(max(miss, 1.0))) if np.isfinite(miss) else np.nan,
    ]


def feature_matrix(histories: Sequence[P.EventHistory]) -> np.ndarray:
    return np.array([history_features(h) for h in histories], dtype=float)


@dataclass
class LogisticModel:
    """Median imputation, standardisation and an L2 logistic regression."""

    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    model: LogisticRegression | None
    constant: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, c: float) -> LogisticModel:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=bool)
        median = np.array(
            [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0 for col in x.T]
        )
        filled = np.where(np.isfinite(x), x, median)
        mean, scale = filled.mean(axis=0), filled.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        constant = float(y.mean())
        model = None
        if 0 < y.sum() < y.size:
            model = LogisticRegression(C=c, max_iter=10_000, tol=1e-8)
            model.fit((filled - mean) / scale, y)
        return cls(median, mean, scale, model, constant)

    def probability(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.model is None:
            return np.full(len(x), self.constant)
        filled = np.where(np.isfinite(x), x, self.median)
        return self.model.predict_proba((filled - self.mean) / self.scale)[:, 1]


class CompactHistory:
    """Logistic regression on ten history features, with a tuned call threshold."""

    procedure = "compact_history"

    def __init__(self, c_grid: Sequence[float], thresholds: np.ndarray):
        self.c_grid = sorted(float(c) for c in c_grid)
        self.thresholds = np.sort(np.asarray(thresholds, dtype=float))[::-1]

    @classmethod
    def from_config(cls, config: dict) -> CompactHistory:
        section = config["compact_history"]
        if tuple(section["features"]) != FEATURES:
            raise ValueError("configured features differ from the implemented ones")
        grid = section["probability_threshold_grid"]
        return cls(section["c_grid"], np.geomspace(grid["low"], grid["high"], grid["count"]))

    def fit(self, train: P.TrainingPartition, seed: int) -> FittedHistory:
        x, latest = feature_matrix(train.histories), latest_risks(train.histories)
        y, high = train.targets, train.labels.high
        splits = list(train.inner_splits())
        best = None  # (loss, -threshold, C)
        for c in self.c_grid:
            held_out = np.full(len(train), np.nan)
            for fit_rows, check_rows in splits:
                model = LogisticModel.fit(x[fit_rows], high[fit_rows], c)
                held_out[check_rows] = model.probability(x[check_rows])
            for threshold in self.thresholds:
                loss = M.esa_loss(y, call_values(latest, held_out >= threshold))
                key = (np.inf if np.isnan(loss) else loss, -float(threshold), c)
                if best is None or key < best:
                    best = key
        return FittedHistory(LogisticModel.fit(x, high, best[2]), best[2], -best[1])


@dataclass
class FittedHistory:
    model: LogisticModel
    c: float
    threshold: float

    @property
    def selected_config_id(self) -> str:
        return f"C={self.c:g};p={self.threshold:.6f}"

    def predict(self, histories: Sequence[P.EventHistory]) -> P.Forecast:
        probability = self.model.probability(feature_matrix(histories))
        latest = latest_risks(histories)
        return P.Forecast(
            call_values(latest, probability >= self.threshold), ranking_score=probability
        )


def candidates(
    config: dict, cascade_config: dict | None = None, history_config: dict | None = None
) -> list:
    """Persistence, the WP2 cascade, the compact model and the WP3 ordered-history model.

    The imported packages read their own frozen configurations unless one is passed.
    """
    built = [
        P.Persistence(),
        r4_cascade.CascadeCandidate(r4_cascade.PRIMARY, cascade_config),
        CompactHistory.from_config(config),
        r4_history.HistoryCandidate("ordered_history", history_config),
    ]
    if [c.procedure for c in built] != config["procedures"]:
        raise ValueError("configured procedures differ from the implemented ones")
    return built


# Landmark predictions.


@dataclass(eq=False)
class Landmark:
    """Outer-test predictions of all procedures at one landmark, one row per eligible event."""

    hours: int
    event_id: np.ndarray
    y: np.ndarray
    target_time_to_tca: np.ndarray
    fold: np.ndarray
    n_messages: np.ndarray
    latest_risk: np.ndarray
    forecast: dict[str, np.ndarray]  # challenge (clipped) forecasts
    ranking: dict[str, np.ndarray]
    selected: dict[str, list[str]]  # per outer fold

    def rows(self, event_ids: np.ndarray) -> np.ndarray:
        """Boolean mask of the given events."""
        return np.isin(self.event_id, event_ids)


def run_landmark(
    hours: int, population: P.Population, folds: Sequence[np.ndarray], procedures: Sequence
) -> Landmark:
    local = folds_for(population, folds)
    records, selected = [], {}
    for candidate in procedures:
        fitted: list = []
        records += P.run_outer_cv(candidate, population, local, fitted_out=fitted)
        selected[candidate.procedure] = [f.selected_config_id for f in fitted]
    forecast, ranking, fold = {}, {}, None
    for name in selected:
        arrays = M.align_records(records, population.labels, name)
        forecast[name], ranking[name] = arrays["challenge"], arrays["ranking"]
        fold = arrays["fold"]
    return Landmark(
        hours=int(hours),
        event_id=np.array(population.event_ids),
        y=np.array(population.labels.final_risk),
        target_time_to_tca=np.array(population.labels.target_time_to_tca),
        fold=fold,
        n_messages=np.array([h.n_messages for h in population.histories]),
        latest_risk=latest_risks(population.histories),
        forecast=forecast,
        ranking=ranking,
        selected=selected,
    )


# Scoring.


def review_share(score: np.ndarray, fold: np.ndarray, budget: float) -> np.ndarray:
    """Per event: probability of being reviewed under the per-block budget, ties at random."""
    score, fold = np.asarray(score, dtype=float), np.asarray(fold)
    share = np.zeros(score.size)
    for block in np.unique(fold):
        where = np.flatnonzero(fold == block)
        order = where[np.argsort(-score[where], kind="stable")]
        quota = int(M.review_count(where.size, budget))
        cut = score[order[quota - 1]]
        above = score[where] > cut
        tied = score[where] == cut
        share[where[above]] = 1.0
        share[where[tied]] = (quota - above.sum()) / tied.sum()
    return share


def bootstrap_sums(
    matrix: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    draws: int,
    seed: int,
    stratified: bool = True,
) -> np.ndarray:
    """Weighted column sums per bootstrap draw, with the strata and stream of ``r4_metrics``."""
    weights = draw_weights(M.bootstrap_strata(y, fold, stratified), draws, seed)
    return np.concatenate([w @ matrix for w in _chunks(weights)])


@lru_cache(maxsize=6)
def _weights(strata: bytes, draws: int, seed: int) -> np.ndarray:
    chunks = M.event_weights(np.frombuffer(strata, dtype=np.int64), draws, seed)
    result = np.concatenate([chunk.astype(np.uint8) for chunk in chunks])
    result.setflags(write=False)
    return result


def draw_weights(strata: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """The draws of ``r4_metrics.event_weights``, kept because many statistics reuse them."""
    return _weights(np.asarray(strata, dtype=np.int64).tobytes(), draws, seed)


def _chunks(weights: np.ndarray):
    for start in range(0, len(weights), M.CHUNK):
        yield weights[start : start + M.CHUNK].astype(float)


@lru_cache(maxsize=128)
def _found_draws(
    score: bytes, y: bytes, fold: bytes, budget: float, draws: int, seed: int, stratified: bool
) -> np.ndarray:
    score, y = np.frombuffer(score), np.frombuffer(y)
    fold = np.frombuffer(fold, dtype=np.int64)
    weights = draw_weights(M.bootstrap_strata(y, fold, stratified), draws, seed)
    positive = M.is_high(y).astype(float)
    return np.concatenate(
        [M._found(score, positive, fold, w, budget).sum(axis=1) for w in _chunks(weights)]
    )


def found_change(
    y: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    fold: np.ndarray,
    config: dict,
    stratified: bool = True,
) -> dict:
    """``r4_metrics.compare_found`` of ``after`` against ``before``, one ranking at a time.

    Rankings shared by several contrasts are resampled once.
    """
    boot, budget = config["bootstrap"], config["review_budget"]
    key = (
        np.asarray(y, float).tobytes(),
        np.asarray(fold, np.int64).tobytes(),
        budget,
        boot["draws"],
        boot["seed"],
        stratified,
    )
    a, b = (_found_draws(np.asarray(s, float).tobytes(), *key) for s in (before, after))
    estimate = (
        M.review_found(y, after, fold, budget)["found"]
        - M.review_found(y, before, fold, budget)["found"]
    )
    summary = M.summarize_draws(estimate, np.round(b - a, 9))
    return {"estimate": summary["estimate"], "ci": summary["ci"]}


def interval(estimate: float, values: np.ndarray) -> dict:
    summary = M.summarize_draws(estimate, values)
    result = {"estimate": summary["estimate"], "ci": summary["ci"]}
    for key in ("undefined_draws", "positive_infinite_draws", "negative_infinite_draws"):
        if summary[key]:
            result[key] = summary[key]
    return result


def change_verdict(result: dict) -> str:
    """``lower``, ``higher`` or ``no demonstrated change`` from a contrast interval."""
    ci = result["ci"]
    if ci is not None and ci[1] < 0:
        return "lower"
    if ci is not None and ci[0] > 0:
        return "higher"
    return "no demonstrated change"


COUNTS = ("tp", "fp", "fn", "calls")


def _counts(pieces_sum: np.ndarray) -> np.ndarray:
    """tp, fp, fn and calls from summed loss pieces (last axis)."""
    tp, fp, fn = np.moveaxis(pieces_sum[..., :3], -1, 0)
    return np.stack([tp, fp, fn, tp + fp], axis=-1)


def procedure_summary(
    y: np.ndarray,
    fold: np.ndarray,
    forecast: np.ndarray,
    ranking: np.ndarray,
    config: dict,
) -> dict:
    boot = config["bootstrap"]
    summary = M.pooled_summary(y, forecast, fold)
    pieces = M.loss_pieces(y, forecast)
    draws = bootstrap_sums(pieces, y, fold, boot["draws"], boot["seed"])
    review = M.review_found(y, ranking, fold, config["review_budget"])
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = draws[:, 0] / draws[:, 4]
    return {
        **{k: summary[k] for k in ("n", "positives", "tp", "fp", "fn", "precision", "mse_hr")},
        "calls": summary["tp"] + summary["fp"],
        "recall": interval(summary["recall"], recall),
        "esa_loss": interval(summary["esa_loss"], M.loss_from_sums(draws)),
        "found_at_budget": review["found"],
        "reviewed_at_budget": review["reviewed"],
    }


def paired_change(
    y: np.ndarray,
    fold: np.ndarray,
    before: tuple[np.ndarray, np.ndarray],
    after: tuple[np.ndarray, np.ndarray],
    config: dict,
    stratified: bool = True,
    found: bool = True,
) -> dict:
    """``after`` minus ``before`` on the same events. Each argument is (forecast, ranking)."""
    boot = config["bootstrap"]
    pieces = np.hstack([M.loss_pieces(y, before[0]), M.loss_pieces(y, after[0])])
    draws = bootstrap_sums(pieces, y, fold, boot["draws"], boot["seed"], stratified)
    total = pieces.sum(axis=0)
    result = {}
    with np.errstate(invalid="ignore"):  # inf - inf when neither side has a true positive
        loss = M.loss_from_sums(total[5:]) - M.loss_from_sums(total[:5])
        loss_draws = M.loss_from_sums(draws[:, 5:]) - M.loss_from_sums(draws[:, :5])
    result["esa_loss"] = interval(float(loss), loss_draws)
    difference = _counts(total[5:]) - _counts(total[:5])
    difference_draws = _counts(draws[:, 5:]) - _counts(draws[:, :5])
    for i, name in enumerate(COUNTS):
        result[name] = interval(float(difference[i]), difference_draws[:, i])
    if found:
        result["found_at_budget"] = found_change(y, before[1], after[1], fold, config, stratified)
    return result


def landmark_report(landmark: Landmark, keep: np.ndarray, config: dict) -> dict:
    """Scores and within-landmark contrasts of all procedures on the ``keep`` events."""
    y, fold = landmark.y[keep], landmark.fold[keep]
    pairs = {n: (landmark.forecast[n][keep], landmark.ranking[n][keep]) for n in landmark.forecast}
    result = {
        "events": int(keep.sum()),
        "positives": int(M.is_high(y).sum()),
        "procedures": {n: procedure_summary(y, fold, *pair, config) for n, pair in pairs.items()},
        "contrasts": {},
    }
    for challenger, comparator in config["contrasts"]:
        change = paired_change(y, fold, pairs[comparator], pairs[challenger], config)
        change["loss_verdict"] = change_verdict(change["esa_loss"])
        result["contrasts"][f"{challenger}_minus_{comparator}"] = change
    return result


def received_new(earlier: Landmark, later: Landmark, event_ids: np.ndarray) -> np.ndarray:
    """Whether each event (in ascending ID order) got a report between the two landmarks."""
    a, b = earlier.rows(event_ids), later.rows(event_ids)
    if not np.array_equal(earlier.event_id[a], later.event_id[b]):
        raise ValueError("landmarks list the events differently")
    extra = later.n_messages[b] - earlier.n_messages[a]
    if (extra < 0).any():
        raise ValueError("a later landmark lost messages")
    return extra > 0


def pair_report(
    earlier: Landmark,
    later: Landmark,
    event_ids: np.ndarray,
    config: dict,
    sensitivity: bool = False,
) -> dict:
    """What waiting from ``earlier`` to ``later`` changes on one fixed set of events."""
    a, b = earlier.rows(event_ids), later.rows(event_ids)
    new = received_new(earlier, later, event_ids)
    y, fold = later.y[b], later.fold[b]
    if not (np.array_equal(y, earlier.y[a]) and np.array_equal(fold, earlier.fold[a])):
        raise ValueError("labels or folds differ between landmarks")
    added = later.n_messages[b] - earlier.n_messages[a]
    high = M.is_high(y)
    result = {
        "events": int(y.size),
        "positives": int(high.sum()),
        "with_new_report": {"events": int(new.sum()), "positives": int(high[new].sum())},
        "without_new_report": {"events": int((~new).sum()), "positives": int(high[~new].sum())},
        "new_reports_per_event": float(added.mean()),
        "procedures": {},
    }
    budget = config["review_budget"]
    for name in later.forecast:
        before = (earlier.forecast[name][a], earlier.ranking[name][a])
        after = (later.forecast[name][b], later.ranking[name][b])
        share_before = review_share(before[1], fold, budget)
        share_after = review_share(after[1], fold, budget)
        entry = {}
        for group, rows, found in (
            ("all", np.ones(y.size, bool), True),
            ("with_new_report", new, False),
            ("without_new_report", ~new, False),
        ):
            if not rows.any():
                entry[group] = None
                continue
            change = paired_change(
                y[rows],
                fold[rows],
                (before[0][rows], before[1][rows]),
                (after[0][rows], after[1][rows]),
                config,
                found=found,
            )
            change["loss_verdict"] = change_verdict(change["esa_loss"])
            change["before"] = _point(y[rows], before[0][rows])
            change["after"] = _point(y[rows], after[0][rows])
            change["budget_reviews"] = [
                float(share_before[rows].sum()),
                float(share_after[rows].sum()),
            ]
            change["budget_found"] = [
                float(share_before[rows & high].sum()),
                float(share_after[rows & high].sum()),
            ]
            # Events whose call changed, split by the truth.
            was, now = M.is_high(before[0][rows]), M.is_high(after[0][rows])
            actual = high[rows]
            change["switches"] = {
                "positives_gained": int((actual & ~was & now).sum()),
                "positives_lost": int((actual & was & ~now).sum()),
                "false_calls_added": int((~actual & ~was & now).sum()),
                "false_calls_removed": int((~actual & was & ~now).sum()),
            }
            entry[group] = change
        if sensitivity:
            entry["unstratified_bootstrap"] = paired_change(
                y, fold, before, after, config, stratified=False
            )
        result["procedures"][name] = entry
    return result


def _point(y: np.ndarray, forecast: np.ndarray) -> dict:
    tp, fp, fn, sse, positives = M.loss_pieces(y, forecast).sum(axis=0)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "calls": int(tp + fp),
        "esa_loss": float(M.loss_from_sums([tp, fp, fn, sse, positives])),
    }


def composition_report(
    earlier: Landmark, later: Landmark, common: np.ndarray, config: dict
) -> dict:
    """Split the change in horizon-specific loss into two parts.

    ``same_events`` is the change on the common cohort. ``cohort_composition`` is the rest: how
    far each landmark's own cohort differs from the common one. It is an accounting identity,
    not a causal decomposition. Draws resample the later landmark's cohort, which holds both.
    """
    boot = config["bootstrap"]
    union = later.event_id
    if not np.isin(earlier.event_id, union).all():
        raise ValueError("cohorts are not nested")
    at_earlier = earlier.rows(union)
    position = np.flatnonzero(np.isin(union, earlier.event_id))
    in_common = np.isin(union, common)
    result = {
        "events_earlier": int(earlier.event_id.size),
        "events_later": int(union.size),
        "events_added": int(union.size - at_earlier.sum()),
        "positives_added": int(M.is_high(later.y).sum() - M.is_high(earlier.y).sum()),
        "procedures": {},
    }
    for name in later.forecast:
        own_later = M.loss_pieces(later.y, later.forecast[name])
        own_earlier = np.zeros_like(own_later)
        own_earlier[position] = M.loss_pieces(earlier.y, earlier.forecast[name])
        pieces = np.hstack(
            [
                own_earlier,
                own_later,
                own_earlier * in_common[:, None],
                own_later * in_common[:, None],
            ]
        )
        draws = bootstrap_sums(pieces, later.y, later.fold, boot["draws"], boot["seed"])

        def parts(sums):
            losses = [M.loss_from_sums(sums[..., i : i + 5]) for i in range(0, 20, 5)]
            with np.errstate(invalid="ignore"):
                total = losses[1] - losses[0]
                same = losses[3] - losses[2]
                return total, same, total - same

        estimates, resampled = parts(pieces.sum(axis=0)), parts(draws)
        result["procedures"][name] = {
            key: interval(float(estimates[i]), resampled[i])
            for i, key in enumerate(("total", "same_events", "cohort_composition"))
        }
    return result
