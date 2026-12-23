"""First later *reported* crossing of -6: an exploratory discrete-time hazard (round 4, WP4).

The population at a landmark is the events whose latest report is below -6. Time after the
landmark is cut into bins. In each bin two things are modelled separately: whether a report
exists (an observation opportunity) and, given a report, whether it is the first one at or
above -6. Nothing here estimates when a risk crossed between reports, and a bin without a
report says nothing about the risk in it. A first reported crossing is not a final high-risk
status: later reports can fall back below -6.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import r4_metrics as M
import r4_protocol as P
from constants import FLOOR_EPS, NEGLIGIBLE_RISK
from r4_landmarks import LogisticModel, bootstrap_sums, folds_for, interval

THRESHOLD = M.HIGH_RISK_THRESHOLD


def streams(frame: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per event (time_to_tca, risk) of every report, oldest first. Outcomes come from here."""
    ordered = frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    return {
        int(event_id): (group["time_to_tca"].to_numpy(float), group["risk"].to_numpy(float))
        for event_id, group in ordered.groupby("event_id", sort=True)
    }


def bin_count(horizon_days: float, bin_days: float) -> int:
    count = int(round(horizon_days / bin_days))
    if not np.isclose(count * bin_days, horizon_days):
        raise ValueError("the landmark must be a whole number of bins")
    return count


def bin_of(times: np.ndarray, horizon_days: float, bin_days: float) -> np.ndarray:
    """Bin k holds horizon - (k+1) w <= t < horizon - k w. The last one also takes t < 0."""
    index = np.ceil(np.round((horizon_days - np.asarray(times)) / bin_days, 9)).astype(int) - 1
    return np.minimum(index, bin_count(horizon_days, bin_days) - 1)


@dataclass(frozen=True, eq=False)
class Outcome:
    """What was reported after the landmark. It is a training target, never an input."""

    observed: np.ndarray  # one flag per bin: at least one report
    crossing_bin: int  # -1 if no later report reaches -6
    crossing_time: float  # time_to_tca of the first such report, NaN without one
    gap_days: float  # from the report before it to that report, NaN without one

    @property
    def crossed(self) -> bool:
        return self.crossing_bin >= 0


def outcome(times: np.ndarray, risk: np.ndarray, horizon_days: float, bin_days: float) -> Outcome:
    later = np.flatnonzero(times < horizon_days)
    observed = np.zeros(bin_count(horizon_days, bin_days), dtype=bool)
    observed[bin_of(times[later], horizon_days, bin_days)] = True
    high = later[risk[later] >= THRESHOLD]
    if not high.size:
        return Outcome(observed, -1, float("nan"), float("nan"))
    first = int(high[0])
    return Outcome(
        observed,
        int(bin_of(times[first], horizon_days, bin_days)),
        float(times[first]),
        float(times[first - 1] - times[first]) if first else float("nan"),
    )


@dataclass(frozen=True, eq=False)
class RiskSet:
    """Events below -6 at a landmark, with what was reported afterwards."""

    horizon_days: float
    bin_days: float
    histories: tuple[P.EventHistory, ...]
    outcomes: tuple[Outcome, ...]
    final_high: np.ndarray

    def __len__(self) -> int:
        return len(self.histories)

    @property
    def event_ids(self) -> np.ndarray:
        return np.array([h.event_id for h in self.histories], dtype=np.int64)

    @property
    def crossed(self) -> np.ndarray:
        return np.array([o.crossed for o in self.outcomes], dtype=bool)

    def take(self, rows: np.ndarray) -> RiskSet:
        return RiskSet(
            self.horizon_days,
            self.bin_days,
            tuple(self.histories[i] for i in rows),
            tuple(self.outcomes[i] for i in rows),
            self.final_high[rows],
        )


def risk_set(population: P.Population, by_event: dict, bin_days: float) -> RiskSet:
    chosen = [i for i, h in enumerate(population.histories) if h.latest_risk < THRESHOLD]
    histories = tuple(population.histories[i] for i in chosen)
    horizon = population.horizon_days
    return RiskSet(
        horizon,
        bin_days,
        histories,
        tuple(outcome(*by_event[h.event_id], horizon, bin_days) for h in histories),
        np.array(population.labels.high[chosen]),
    )


def crossing_counts(data: RiskSet) -> dict:
    crossed = data.crossed
    return {
        "below_threshold_at_landmark": len(data),
        "later_reported_crossing": int(crossed.sum()),
        "crossed_and_final_high": int((crossed & data.final_high).sum()),
        "crossed_then_final_below": int((crossed & ~data.final_high).sum()),
        "final_high_without_reported_crossing": int((~crossed & data.final_high).sum()),
    }


# Features. All come from the history at the landmark.


def state_features(history: P.EventHistory) -> dict[str, float]:
    risk = history.risk
    floor = risk[-1] <= NEGLIGIBLE_RISK + FLOOR_EPS
    return {
        "risk_gap": 0.0 if floor else float(risk[-1] - THRESHOLD),
        "latest_at_floor": float(floor),
        "reported_high_before": float((risk >= THRESHOLD).any()),
        "log_n_messages": float(np.log(risk.size)),
        "message_age_days": float(history.time_to_tca[-1] - history.horizon_days),
    }


CROSSING_FEATURES = ("risk_gap", "latest_at_floor", "reported_high_before", "log_bin_time")
OBSERVATION_STATE = ("risk_gap", "latest_at_floor", "log_n_messages", "message_age_days")


def bin_rows(
    histories: Sequence[P.EventHistory], bin_days: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """(crossing matrix, observation matrix, bins), one row per event and bin, event major."""
    horizon = histories[0].horizon_days
    bins = bin_count(horizon, bin_days)
    midpoints = horizon - (np.arange(bins) + 0.5) * bin_days
    states = [state_features(h) for h in histories]
    crossing = np.array(
        [
            [
                s["risk_gap"],
                s["latest_at_floor"],
                s["reported_high_before"],
                float(np.log(mid + bin_days / 2)),
            ]
            for s in states
            for mid in midpoints
        ]
    )
    state = np.array([[s[name] for name in OBSERVATION_STATE] for s in states])
    observation = np.hstack([np.tile(np.eye(bins), (len(states), 1)), np.repeat(state, bins, 0)])
    return crossing, observation, bins


@dataclass(frozen=True, eq=False)
class HazardModel:
    bin_days: float
    observation: LogisticModel
    crossing: LogisticModel

    @classmethod
    def fit(cls, train: RiskSet, c: float) -> HazardModel:
        crossing, observation, bins = bin_rows(train.histories, train.bin_days)
        observed = np.concatenate([o.observed for o in train.outcomes])
        first = np.zeros(len(train) * bins, dtype=bool)
        at_risk = np.ones(len(train) * bins, dtype=bool)
        for i, result in enumerate(train.outcomes):
            if result.crossed:
                first[i * bins + result.crossing_bin] = True
                at_risk[i * bins + result.crossing_bin + 1 : (i + 1) * bins] = False
        reported = at_risk & observed
        return cls(
            train.bin_days,
            LogisticModel.fit(observation[at_risk], observed[at_risk], c),
            LogisticModel.fit(crossing[reported], first[reported], c),
        )

    def predict(self, histories: Sequence[P.EventHistory]) -> tuple[np.ndarray, np.ndarray]:
        """(P(report in bin), P(first crossing | report in bin)), each events by bins."""
        crossing, observation, bins = bin_rows(histories, self.bin_days)
        return (
            self.observation.probability(observation).reshape(-1, bins),
            self.crossing.probability(crossing).reshape(-1, bins),
        )


def incidence(p_report: np.ndarray, p_crossing: np.ndarray) -> np.ndarray:
    """Probability that the first reported crossing falls in each bin (events by bins)."""
    hazard = p_report * p_crossing
    survival = np.cumprod(1 - hazard, axis=1)
    before = np.hstack([np.ones((len(hazard), 1)), survival[:, :-1]])
    return before * hazard


# Feasibility and evaluation.


def feasibility(data: RiskSet, folds: Sequence[np.ndarray], config: dict) -> dict:
    """Data support only; no model is fitted here."""
    rules = config["hazard"]["feasibility"]
    parameters = len(config["hazard"]["crossing_features"]) + 1
    ids, crossed = data.event_ids, data.crossed
    training = [int(crossed[~np.isin(ids, fold)].sum()) for fold in folds]
    gaps = np.array([o.gap_days for o in data.outcomes if o.crossed])
    localised = float(np.mean(gaps <= data.bin_days)) if gaps.size else 0.0
    per_parameter = min(training) / parameters
    reasons = []
    if per_parameter < rules["min_crossings_per_parameter_in_every_training_fold"]:
        reasons.append(
            f"only {min(training)} training crossings in the thinnest outer fold for "
            f"{parameters} parameters ({per_parameter:.1f} per parameter, "
            f"{rules['min_crossings_per_parameter_in_every_training_fold']} required)"
        )
    if localised < rules["min_share_of_crossings_localised_within_one_bin"]:
        reasons.append(
            f"{localised:.0%} of first crossings follow the previous report within one bin "
            f"({rules['min_share_of_crossings_localised_within_one_bin']:.0%} required)"
        )
    return {
        "feasible": not reasons,
        "reasons": reasons,
        "parameters": parameters,
        "crossings": int(crossed.sum()),
        "training_crossings_by_fold": training,
        "share_localised_within_one_bin": localised,
        "median_gap_days": float(np.median(gaps)) if gaps.size else None,
        "max_gap_days": float(gaps.max()) if gaps.size else None,
    }


def cross_validate(data: RiskSet, folds: Sequence[np.ndarray], config: dict) -> dict:
    """Outer-fold predictions. Each model sees outcomes of training-fold events only."""
    c = config["hazard"]["c"]
    ids = data.event_ids
    bins = bin_count(data.horizon_days, data.bin_days)
    n = len(data)
    fold = np.full(n, -1)
    p_report, p_crossing = np.zeros((n, bins)), np.zeros((n, bins))
    base, latest = np.zeros(n), np.zeros(n)
    report_rate = np.zeros((n, bins))
    x = np.array(
        [[s["risk_gap"], s["latest_at_floor"]] for s in map(state_features, data.histories)]
    )
    crossed = data.crossed
    for number, test_ids in enumerate(folds):
        test = np.flatnonzero(np.isin(ids, test_ids))
        train = np.flatnonzero(~np.isin(ids, test_ids))
        fold[test] = number
        model = HazardModel.fit(data.take(train), c)
        p_report[test], p_crossing[test] = model.predict([data.histories[i] for i in test])
        base[test] = crossed[train].mean()
        training = data.take(train)
        observed = np.array([o.observed for o in training.outcomes])
        open_bins = at_risk_bins(training.outcomes, bins)
        report_rate[test] = (observed & open_bins).sum(axis=0) / open_bins.sum(axis=0)
        latest[test] = LogisticModel.fit(x[train], crossed[train], c).probability(x[test])
    if (fold < 0).any():
        raise ValueError("the folds do not cover the risk set")
    per_bin = incidence(p_report, p_crossing)
    return {
        "fold": fold,
        "incidence": per_bin,
        "p_report": p_report,
        "report_rate": report_rate,
        "probability": per_bin.sum(axis=1),
        "base_rate": base,
        "latest_risk": latest,
    }


def at_risk_bins(outcomes: Sequence[Outcome], bins: int) -> np.ndarray:
    """Events by bins: true up to and including the bin of the first reported crossing."""
    last = np.array([o.crossing_bin if o.crossed else bins - 1 for o in outcomes])
    return np.arange(bins) <= last[:, None]


def weighted_auc(score: np.ndarray, positive: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUC per weight row; tied scores count one half."""
    order = np.argsort(score, kind="stable")
    ranked = score[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    w = np.atleast_2d(weights)[:, order]
    pos = np.add.reduceat(w * positive[order], starts, axis=1)
    neg = np.add.reduceat(w * ~positive[order], starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    total = pos.sum(axis=1) * neg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + neg / 2)).sum(axis=1) / total


def evaluate(data: RiskSet, predictions: dict, config: dict) -> dict:
    boot = config["bootstrap"]
    crossed = data.crossed
    truth = crossed.astype(float)
    names = ("probability", "base_rate", "latest_risk")
    errors = np.column_stack([(predictions[name] - truth) ** 2 for name in names])
    # Strata are outer block by crossing outcome.
    strata_values = np.where(crossed, THRESHOLD, THRESHOLD - 1)
    fold = predictions["fold"]
    # Whether a bin holds a report: squared errors over the bins still at risk, per event.
    bins = predictions["incidence"].shape[1]
    observed = np.array([o.observed for o in data.outcomes], dtype=float)
    open_bins = at_risk_bins(data.outcomes, bins)
    report_errors = np.column_stack(
        [
            (((predictions[name] - observed) ** 2) * open_bins).sum(axis=1)
            for name in ("p_report", "report_rate")
        ]
    )
    matrix = np.column_stack([errors, np.ones(len(data)), report_errors, open_bins.sum(axis=1)])
    draws = bootstrap_sums(matrix, strata_values, fold, boot["draws"], boot["seed"])
    brier_draws = draws[:, :3] / draws[:, 3:4]
    report_draws = draws[:, 4:6] / draws[:, 6:7]
    report_brier = report_errors.sum(axis=0) / open_bins.sum()
    brier = errors.mean(axis=0)
    auc_draws = {name: [] for name in ("probability", "latest_risk")}
    for weights in M.event_weights(
        M.bootstrap_strata(strata_values, fold), boot["draws"], boot["seed"]
    ):
        for name, store in auc_draws.items():
            store.append(weighted_auc(predictions[name], crossed, weights))
    auc = {
        name: float(weighted_auc(predictions[name], crossed, np.ones(len(data)))[0])
        for name in auc_draws
    }
    drawn = {name: np.concatenate(store) for name, store in auc_draws.items()}

    observed_first = np.zeros(bins)
    opportunities, expected_opportunities = np.zeros(bins), np.zeros(bins)
    at_risk_events = np.zeros(bins)
    for i, result in enumerate(data.outcomes):
        last = result.crossing_bin if result.crossed else bins - 1
        if result.crossed:
            observed_first[result.crossing_bin] += 1
        at_risk_events[: last + 1] += 1
        opportunities[: last + 1] += result.observed[: last + 1]
        expected_opportunities[: last + 1] += predictions["p_report"][i, : last + 1]
    midpoints_hours = 24 * (data.horizon_days - (np.arange(bins) + 0.5) * data.bin_days)
    return {
        "events": len(data),
        "crossings": int(crossed.sum()),
        "expected_crossings": float(predictions["probability"].sum()),
        "brier": {
            "hazard": interval(float(brier[0]), brier_draws[:, 0]),
            "base_rate": float(brier[1]),
            "latest_risk": float(brier[2]),
            "hazard_minus_base_rate": interval(
                float(brier[0] - brier[1]), brier_draws[:, 0] - brier_draws[:, 1]
            ),
            "hazard_minus_latest_risk": interval(
                float(brier[0] - brier[2]), brier_draws[:, 0] - brier_draws[:, 2]
            ),
        },
        "auc": {
            "hazard": interval(auc["probability"], drawn["probability"]),
            "latest_risk": interval(auc["latest_risk"], drawn["latest_risk"]),
            "hazard_minus_latest_risk": interval(
                auc["probability"] - auc["latest_risk"],
                drawn["probability"] - drawn["latest_risk"],
            ),
        },
        "report_in_bin": {
            "rows": int(open_bins.sum()),
            "brier_model": float(report_brier[0]),
            "brier_bin_rate": float(report_brier[1]),
            "model_minus_bin_rate": interval(
                float(report_brier[0] - report_brier[1]), report_draws[:, 0] - report_draws[:, 1]
            ),
        },
        "bins": [
            {
                "midpoint_hours": float(midpoints_hours[k]),
                "events_not_yet_crossed": int(at_risk_events[k]),
                "with_a_report": int(opportunities[k]),
                "expected_with_a_report": float(expected_opportunities[k]),
                "first_crossings": int(observed_first[k]),
                "expected_first_crossings": float(predictions["incidence"][:, k].sum()),
            }
            for k in range(bins)
        ],
    }


def analyse(
    population: P.Population, by_event: dict, folds: Sequence[np.ndarray], config: dict
) -> tuple[dict, dict | None]:
    """Counts, feasibility and, only if feasible, the cross-validated evaluation."""
    data = risk_set(population, by_event, config["hazard"]["bin_days"])
    local = folds_for(population, folds)
    result = {"counts": crossing_counts(data), "feasibility": feasibility(data, local, config)}
    if not result["feasibility"]["feasible"]:
        return result, None
    predictions = cross_validate(data, local, config)
    result["evaluation"] = evaluate(data, predictions, config)
    return result, {
        "event_id": data.event_ids,
        "fold": predictions["fold"],
        "probability": predictions["probability"],
        "base_rate": predictions["base_rate"],
        "latest_risk": predictions["latest_risk"],
        "crossed": data.crossed,
    }
