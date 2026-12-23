"""Round 4 WP3: matched model families that isolate the value of CDM history.

Every family shares learners, severity options, call rates and the inner-fold selection of
``experiments/r4/history_config.json``. Only the features differ, and they are computed from
``EventHistory`` objects, which hold nothing after the horizon. Retrospective, like all of
round 4.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import r4_metrics as M
import r4_protocol as P
from constants import OBJECT_TYPE_LEVELS
from r4_sequence import SequenceFeatures, channel_values, signed_log
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge

CONFIG_PATH = P.ROOT / "experiments/r4/history_config.json"
NOT_A_CALL = M.CLIP_VALUE
# Shortest interval used as a divisor, so that nearly tied messages give bounded rates.
MIN_INTERVAL_DAYS = 1.0 / 24.0
TREND_COLUMNS = (
    "risk",
    "risk_clipped",
    "max_risk_estimate",
    "max_risk_scaling",
    "miss_distance",
    "relative_speed",
    "mahalanobis_distance",
    "t_sigma_r",
    "t_sigma_t",
    "t_sigma_n",
    "c_sigma_r",
    "c_sigma_t",
    "c_sigma_n",
    "t_obs_used",
    "c_obs_used",
)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Features. One row per history, no fitted statistic, no label.


def latest_row(history: P.EventHistory) -> list[float]:
    risk = history.latest_risk
    return [risk, float(risk <= -29.9), max(risk, -10.0), max(risk, -7.0), float(risk >= -6.0)]


def snapshot_row(history: P.EventHistory) -> list[float]:
    """The latest message: every numeric field except the mission number, and the object type."""
    latest = history.values[-1]
    keep = [i for i, name in enumerate(history.columns) if name not in ("mission_id", "risk")]
    fields = signed_log(latest[keep])
    by_name = dict(zip(history.columns, latest, strict=True))
    gap = by_name.get("max_risk_estimate", np.nan) - history.latest_risk
    object_type = history.c_object_type[-1]
    if object_type not in {label for label, _ in OBJECT_TYPE_LEVELS}:
        object_type = "UNKNOWN"
    return [
        *latest_row(history),
        *fields,
        gap,
        float(np.sum(~np.isfinite(latest))),
        *(float(object_type == label) for label, _ in OBJECT_TYPE_LEVELS),
    ]


def _series(history: P.EventHistory, name: str) -> np.ndarray:
    values = channel_values(history, name)
    return signed_log(values) if name == "max_risk_scaling" else values


def unordered_row(history: P.EventHistory) -> list[float]:
    """Snapshot plus summaries of the earlier messages that ignore their order."""
    n = history.n_messages
    row = [*snapshot_row(history), float(n), float(n == 1)]
    for name in TREND_COLUMNS:
        series = _series(history, name)
        earlier = np.sort(series[:-1][np.isfinite(series[:-1])])  # sorted: order cannot matter
        if earlier.size:
            mean = float(earlier.mean())
            row += [mean, float(earlier.std()), earlier[0], earlier[-1], series[-1] - mean]
        else:
            row += [np.nan] * 5
    earlier_risk = history.risk[:-1]
    if earlier_risk.size:
        row += [float(np.mean(earlier_risk >= -6.0)), float(np.mean(earlier_risk <= -29.9))]
    else:
        row += [np.nan, np.nan]
    return row


def _slope(values: np.ndarray, elapsed: np.ndarray) -> float:
    if values.size < 2:
        return np.nan
    centred = elapsed - elapsed.mean()
    spread = float(centred @ centred)
    return float(centred @ (values - values.mean()) / spread) if spread > 1e-8 else 0.0


def trajectory_row(history: P.EventHistory) -> list[float]:
    """Time-aware changes, slopes and update intervals of one history."""
    times = history.time_to_tca
    elapsed = times[0] - times
    intervals = np.diff(elapsed)
    decay = 0.5 ** (elapsed[-1] - elapsed)  # half life of one day
    row = []
    for name in TREND_COLUMNS:
        series = _series(history, name)
        seen = np.isfinite(series)
        values, when = series[seen], elapsed[seen]
        if values.size < 2:
            row += [np.nan] * 7
            continue
        step = values[-1] - values[-2]
        row += [
            step,
            step / max(when[-1] - when[-2], MIN_INTERVAL_DAYS),
            values[-1] - values[0],
            _slope(values, when),
            _slope(values[-3:], when[-3:]),
            values[-1] - float(np.average(values, weights=decay[seen])),
            float(np.mean(np.abs(np.diff(values)))),
        ]
    risk = history.risk
    high = risk >= -6.0
    run = int(high.size if high.all() else np.argmin(high[::-1]))
    row += [
        float(run),
        float(elapsed[-1] - elapsed[len(risk) - 1 - int(np.argmax(risk[::-1]))]),
        float(np.sign(risk[-1] - risk[-2])) if risk.size > 1 else 0.0,
        float(intervals[-1]) if intervals.size else np.nan,
        float(intervals.mean()) if intervals.size else np.nan,
        float(intervals.max()) if intervals.size else np.nan,
        float(elapsed[-1]),
    ]
    return row


def ordered_row(history: P.EventHistory) -> list[float]:
    return [*unordered_row(history), *trajectory_row(history)]


def cadence_row(history: P.EventHistory) -> list[float]:
    """Message count and age only."""
    times = history.time_to_tca
    return [
        float(history.n_messages),
        float(times[-1] - history.horizon_days),
        float(times[0] - history.horizon_days),
    ]


def latest_cadence_row(history: P.EventHistory) -> list[float]:
    return [*latest_row(history), *cadence_row(history)]


ROWS = {
    "latest_risk_model": latest_row,
    "snapshot_model": snapshot_row,
    "unordered_history": unordered_row,
    "ordered_history": ordered_row,
    "cadence_only": cadence_row,
    "latest_cadence": latest_cadence_row,
}


def feature_matrix(histories: Sequence[P.EventHistory], family: str) -> np.ndarray:
    matrix = np.array([ROWS[family](h) for h in histories], dtype=float)
    return np.where(np.isfinite(matrix), matrix, np.nan)


# Falsification control.


def shuffle_earlier(history: P.EventHistory, seed: int) -> P.EventHistory:
    """Permute the messages before the latest one among their time slots.

    The message times and the latest message stay where they are. The permutation depends on
    the seed and the event only.
    """
    n = history.n_messages
    if n < 3:
        return history
    order = np.r_[np.random.default_rng([seed, history.event_id]).permutation(n - 1), n - 1]
    values = np.array(history.values)[order]
    time_column = history.columns.index("time_to_tca")
    values[:, time_column] = history.time_to_tca
    return P.EventHistory(
        history.event_id,
        history.population,
        history.horizon_days,
        history.columns,
        values,
        tuple(history.c_object_type[i] for i in order),
    )


# Learners.


class Preprocessor:
    """Median imputation and scaling, fitted on training rows."""

    def __init__(self, matrix: np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns that are all missing
            median = np.nanmedian(matrix, axis=0)
        self.median = np.where(np.isfinite(median), median, 0.0)
        filled = self._fill(matrix)
        self.mean = filled.mean(axis=0)
        scale = filled.std(axis=0)
        self.scale = np.where(scale > 1e-9, scale, 1.0)

    def _fill(self, matrix):
        return np.where(np.isfinite(matrix), matrix, self.median)

    def __call__(self, matrix: np.ndarray) -> np.ndarray:
        return np.clip((self._fill(matrix) - self.mean) / self.scale, -8.0, 8.0)


def fit_learner(kind: str, spec: dict, matrix, scaled, positive, prep, seed: int):
    """Return ``matrix -> probability of a high final risk``."""
    if positive.all() or not positive.any():
        constant = float(positive.mean())
        return lambda x: np.full(len(x), constant)
    if kind == "logistic":
        model = LogisticRegression(C=spec["C"], max_iter=5000).fit(scaled, positive)
        return lambda x: model.predict_proba(prep(x))[:, 1]
    settings = {key: value for key, value in spec.items() if key != "id"}
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **settings)
    model.fit(matrix, positive)
    return lambda x: model.predict_proba(x)[:, 1]


def fit_severity(settings: dict, scaled, prep, targets):
    """Final risk given that it is high, one function ``(matrix, latest) -> value`` per option."""
    high = M.is_high(targets)
    if not high.any():
        return {name: lambda x, latest: np.full(len(x), -6.0) for name in settings["options"]}
    mean, top = float(targets[high].mean()), float(targets[high].max())
    weight = settings["blend_weight"]
    ridge = Ridge(alpha=settings["ridge_alpha"]).fit(scaled[high], targets[high] - mean)
    options = {
        "latest": lambda x, latest: np.maximum(latest, -6.0),
        "mean": lambda x, latest: np.full(len(x), mean),
        "blend": lambda x, latest: weight * np.maximum(latest, -6.0) + (1 - weight) * mean,
        "ridge": lambda x, latest: np.clip(mean + ridge.predict(prep(x)), -6.0, top),
    }
    return {name: options[name] for name in settings["options"]}


def call_forecast(probability, threshold, severity, latest) -> np.ndarray:
    """Severity for called events, otherwise the latest risk held below the threshold."""
    return np.where(
        probability >= threshold,
        np.maximum(severity, M.HIGH_RISK_THRESHOLD),
        np.minimum(latest, NOT_A_CALL),
    )


def call_threshold(probability: np.ndarray, rate: float) -> float:
    count = min(probability.size, max(1, round(rate * probability.size)))
    return float(np.sort(probability)[-count])


def log_loss(positive, probability) -> float:
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    return float(-np.mean(np.where(positive, np.log(p), np.log1p(-p))))


def select_forecast(targets, latest, probability: dict, severity: dict, rates) -> list[dict]:
    """Every (learner, severity, call rate) with its pooled inner loss, in grid order."""
    table = []
    for config_id, p in probability.items():
        for name, values in severity.items():
            for rate in rates:
                threshold = call_threshold(p, rate)
                forecast = call_forecast(p, threshold, values, latest)
                loss = M.esa_loss(targets, forecast)
                table.append(
                    {
                        "learner": config_id,
                        "severity": name,
                        "rate": rate,
                        "threshold": threshold,
                        "loss": loss if math.isfinite(loss) else math.inf,
                    }
                )
    return table


# Candidates.


class FittedHistory:
    def __init__(self, builder, models, severity, forecasts, rankings, info):
        self.builder, self.models, self.severity = builder, models, severity
        self.forecasts, self.rankings, self.info = forecasts, rankings, info
        best, rank = forecasts["all"], rankings["all"]
        self.selected_config_id = (
            f"fc={best['learner']}|sev={best['severity']}|rate={best['rate']}|rank={rank}"
        )

    def predict(self, histories: Sequence[P.EventHistory], kind: str = "all") -> P.Forecast:
        """``kind`` restricts the choice to one learner family (secondary reporting)."""
        matrix = self.builder(histories)
        latest = np.array([h.latest_risk for h in histories])
        choice = self.forecasts[kind]
        raw = call_forecast(
            self.models[choice["learner"]](matrix),
            choice["threshold"],
            self.severity[choice["severity"]](matrix, latest),
            latest,
        )
        return P.Forecast(raw, ranking_score=self.models[self.rankings[kind]](matrix))


class HistoryCandidate:
    """One feature family, with learner, severity and call rate chosen on the inner folds."""

    def __init__(self, family: str, config: dict | None = None, shuffle_seed: int | None = None):
        self.config = load_config() if config is None else config
        if family not in self.config["families"]:
            raise ValueError(f"unknown family {family!r}")
        self.family, self.shuffle_seed = family, shuffle_seed
        self.procedure = family if shuffle_seed is None else f"ordered_shuffled_s{shuffle_seed}"
        self.kinds = self.config["family_learners"][family]
        self._rows: dict[int, tuple[P.EventHistory, np.ndarray]] = {}

    def _prepare(self, histories):
        if self.shuffle_seed is None:
            return list(histories)
        return [shuffle_earlier(h, self.shuffle_seed) for h in histories]

    def _table(self, histories, family: str) -> np.ndarray:
        """Feature rows, computed once per history object (the rows learn nothing)."""
        for history in histories:
            if id(history) not in self._rows:
                row = feature_matrix(self._prepare([history]), family)[0]
                self._rows[id(history)] = (history, row)
        return np.array([self._rows[id(h)][1] for h in histories])

    def builder(self, fit_histories):
        """``histories -> matrix``. Only the sequence family learns from ``fit_histories``."""
        if self.family != "sequence_model":
            return lambda histories: self._table(histories, self.family)
        sequence = SequenceFeatures(self.config["sequence"]).fit(self._prepare(fit_histories))

        def build(histories):
            return np.hstack(
                [
                    self._table(histories, "snapshot_model"),
                    sequence.transform(self._prepare(histories)),
                ]
            )

        return build

    def _specs(self):
        return [(kind, spec) for kind in self.kinds for spec in self.config["learners"][kind]]

    def fit(self, train: P.TrainingPartition, seed: int) -> FittedHistory:
        histories, targets = list(train.histories), train.targets
        positive = M.is_high(targets)
        latest = np.array([h.latest_risk for h in histories])
        severity_settings = self.config["severity"]
        probability = {spec["id"]: np.full(len(train), np.nan) for _, spec in self._specs()}
        severity = {name: np.full(len(train), np.nan) for name in severity_settings["options"]}
        for fit, held in train.inner_splits():
            fit_histories = [histories[i] for i in fit]
            build = self.builder(fit_histories)
            matrix, validation = build(fit_histories), build([histories[i] for i in held])
            prep = Preprocessor(matrix)
            scaled = prep(matrix)
            for kind, spec in self._specs():
                model = fit_learner(kind, spec, matrix, scaled, positive[fit], prep, seed)
                probability[spec["id"]][held] = model(validation)
            options = fit_severity(severity_settings, scaled, prep, targets[fit])
            for name, predict in options.items():
                severity[name][held] = predict(validation, latest[held])

        table = select_forecast(targets, latest, probability, severity, self.config["call_rates"])
        ranking_loss = {key: log_loss(positive, p) for key, p in probability.items()}
        forecasts, rankings = {}, {}
        for group in ("all", *self.kinds):
            ids = [spec["id"] for kind, spec in self._specs() if group in ("all", kind)]
            forecasts[group] = min((r for r in table if r["learner"] in ids), key=_loss_of)
            rankings[group] = min(ids, key=ranking_loss.__getitem__)

        build = self.builder(histories)
        matrix = build(histories)
        prep = Preprocessor(matrix)
        scaled = prep(matrix)
        wanted = {c["learner"] for c in forecasts.values()} | set(rankings.values())
        models = {
            spec["id"]: fit_learner(kind, spec, matrix, scaled, positive, prep, seed)
            for kind, spec in self._specs()
            if spec["id"] in wanted
        }
        final_severity = fit_severity(severity_settings, scaled, prep, targets)
        info = {
            "outer_fold": train.outer_fold,
            "n_features": int(matrix.shape[1]),
            "forecast": forecasts,
            "ranking": rankings,
            "ranking_log_loss": ranking_loss,
        }
        return FittedHistory(build, models, final_severity, forecasts, rankings, info)


def _loss_of(row: dict) -> float:
    return row["loss"]


class StandInThreshold:
    """Tuned-threshold persistence: the private comparator used until the WP2 cascade exists."""

    procedure = "standin_threshold"

    def __init__(self, config: dict | None = None):
        grid = (load_config() if config is None else config)["standin_threshold"]["thresholds"]
        count = round((grid["stop"] - grid["start"]) / grid["step"]) + 1
        self.grid = [round(grid["start"] + i * grid["step"], 4) for i in range(count)]

    def fit(self, train: P.TrainingPartition, seed: int) -> FittedThreshold:
        latest = np.array([h.latest_risk for h in train.histories])
        losses = []
        for threshold in self.grid:
            loss = M.esa_loss(train.targets, threshold_forecast(latest, threshold))
            losses.append(loss if math.isfinite(loss) else math.inf)
        return FittedThreshold(self.grid[int(np.argmin(losses))])


def threshold_forecast(latest: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(
        latest >= threshold,
        np.maximum(latest, M.HIGH_RISK_THRESHOLD),
        np.minimum(latest, NOT_A_CALL),
    )


class FittedThreshold:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self.selected_config_id = f"threshold={threshold}"
        self.info = {"threshold": threshold}

    def predict(self, histories: Sequence[P.EventHistory]) -> P.Forecast:
        latest = np.array([h.latest_risk for h in histories])
        return P.Forecast(threshold_forecast(latest, self.threshold), ranking_score=latest)
