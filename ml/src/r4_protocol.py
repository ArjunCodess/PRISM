"""Round 4 evaluation contract: types, partitions, candidate interface and runners.

Every other round 4 package imports these. A model sees ``EventHistory`` objects, which hold
only the messages at or before the horizon. Labels travel separately, and fitting or selection
accepts them only inside a ``TrainingPartition``, which refuses official data. All evaluation
populations were examined in earlier rounds (``docs/R4_PROTOCOL.md``).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import ClassVar, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from r4_metrics import clip_challenge, is_high
from selector import id_blocks

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "experiments/r4/protocol.json"
SPLITS_PATH = ROOT / "experiments/r4/splits.json"

PRIMARY_HORIZON_DAYS = 2.0
ID_PARTITION = "id_blocks"
# Names that may never appear among the model-facing message columns.
FORBIDDEN_COLUMNS = frozenset(
    {"y", "true_risk", "target_risk", "target_time_to_tca", "final_risk", "full_history"}
)


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def content_digest(value) -> str:
    """SHA-256 of canonical JSON, so line endings and key order do not matter."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def ids_digest(event_ids) -> str:
    return content_digest(sorted(int(i) for i in event_ids))


def _frozen(values, dtype=float) -> np.ndarray:
    """A read-only copy that owns its data, so no view can reach rows it was cut from."""
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


# Official-label guard.


class OfficialLabelError(RuntimeError):
    """Official labels reached, or were requested by, a fit or selection step."""


_forbidden_depth = 0
_forbidden_lock = threading.Lock()


@contextmanager
def official_labels_forbidden():
    """While active, in any thread of the process, official labels cannot be loaded."""
    global _forbidden_depth
    with _forbidden_lock:
        _forbidden_depth += 1
    try:
        yield
    finally:
        with _forbidden_lock:
            _forbidden_depth -= 1


def require_official_access(purpose: str) -> None:
    if purpose != "evaluation":
        raise OfficialLabelError("official labels may be loaded for evaluation only")
    if _forbidden_depth:
        raise OfficialLabelError("official labels requested during a fit or selection step")


# Typed data.


@dataclass(frozen=True, eq=False)
class EventHistory:
    """The messages of one event at or before the horizon, oldest first.

    ``event_id`` identifies the row and is not a feature.
    """

    event_id: int
    population: str
    horizon_days: float
    columns: tuple[str, ...]
    values: np.ndarray
    c_object_type: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "values", _frozen(self.values))
        if self.population not in ("development", "official"):
            raise ValueError(f"unknown population {self.population!r}")
        if FORBIDDEN_COLUMNS & set(self.columns):
            raise ValueError(f"forbidden columns: {sorted(FORBIDDEN_COLUMNS & set(self.columns))}")
        if self.values.ndim != 2 or self.values.shape[1] != len(self.columns):
            raise ValueError("values must be messages by columns")
        if not len(self.values) or len(self.c_object_type) != len(self.values):
            raise ValueError("an event needs at least one message and one object type each")
        times = self.column("time_to_tca")
        if not (times >= self.horizon_days).all():
            raise ValueError(f"event {self.event_id}: a message is later than the horizon")
        if not (np.diff(times) < 0).all():
            raise ValueError(f"event {self.event_id}: messages must run towards closest approach")

    @property
    def n_messages(self) -> int:
        return len(self.values)

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.columns.index(name)]

    @property
    def time_to_tca(self) -> np.ndarray:
        return self.column("time_to_tca")

    @property
    def risk(self) -> np.ndarray:
        return self.column("risk")

    @property
    def latest_risk(self) -> float:
        return float(self.risk[-1])

    def to_frame(self) -> pd.DataFrame:
        """A fresh, writable message table with ``event_id`` and ``c_object_type``."""
        frame = pd.DataFrame(np.array(self.values), columns=list(self.columns))
        frame.insert(0, "event_id", self.event_id)
        frame["c_object_type"] = list(self.c_object_type)
        return frame


@dataclass(frozen=True, eq=False)
class _Labels:
    event_id: np.ndarray
    final_risk: np.ndarray
    target_time_to_tca: np.ndarray
    population: ClassVar[str]

    def __post_init__(self):
        object.__setattr__(self, "event_id", _frozen(self.event_id, np.int64))
        object.__setattr__(self, "final_risk", _frozen(self.final_risk))
        object.__setattr__(self, "target_time_to_tca", _frozen(self.target_time_to_tca))
        shape = self.event_id.shape
        if self.final_risk.shape != shape or self.target_time_to_tca.shape != shape:
            raise ValueError("label columns differ in length")
        if np.unique(self.event_id).size != self.event_id.size:
            raise ValueError("one label per event is required")
        if not np.isfinite(self.final_risk).all():
            raise ValueError("labels must be finite")

    def __len__(self) -> int:
        return self.event_id.size

    @property
    def high(self) -> np.ndarray:
        return is_high(self.final_risk)

    def take(self, index):
        return type(self)(
            self.event_id[index], self.final_risk[index], self.target_time_to_tca[index]
        )


class DevelopmentLabels(_Labels):
    population = "development"


class EvaluationLabels(_Labels):
    """Official test labels. Scoring takes them; nothing that fits or selects does."""

    population = "official"


@dataclass(frozen=True, eq=False)
class Population:
    """Development histories with their labels, in the same event order."""

    histories: tuple[EventHistory, ...]
    labels: DevelopmentLabels

    def __post_init__(self):
        object.__setattr__(self, "histories", tuple(self.histories))
        if not isinstance(self.labels, DevelopmentLabels):
            raise OfficialLabelError("a training population takes development labels only")
        if any(h.population != "development" for h in self.histories):
            raise OfficialLabelError("official events cannot enter a training population")
        ids = np.array([h.event_id for h in self.histories], dtype=np.int64)
        if not np.array_equal(ids, self.labels.event_id):
            raise ValueError("histories and labels must list the same events in the same order")
        if len({h.horizon_days for h in self.histories}) != 1:
            raise ValueError("one horizon per population")

    def __len__(self) -> int:
        return len(self.histories)

    @property
    def event_ids(self) -> np.ndarray:
        return self.labels.event_id

    @property
    def horizon_days(self) -> float:
        return self.histories[0].horizon_days

    def positions(self, event_ids) -> np.ndarray:
        """Row positions of the given events, in population order."""
        wanted = np.asarray(event_ids, dtype=np.int64)
        chosen = np.flatnonzero(np.isin(self.event_ids, wanted))
        if chosen.size != wanted.size:
            raise ValueError("unknown or repeated event IDs")
        return chosen


@dataclass(frozen=True, eq=False)
class TrainingPartition:
    """Everything a candidate may learn from: training histories, labels and inner folds."""

    histories: tuple[EventHistory, ...]
    labels: DevelopmentLabels
    inner_fold: np.ndarray
    outer_fold: int
    partition: str

    def __post_init__(self):
        Population(self.histories, self.labels)  # population, label type and alignment checks
        object.__setattr__(self, "histories", tuple(self.histories))
        object.__setattr__(self, "inner_fold", _frozen(self.inner_fold, np.int64))
        if self.inner_fold.shape != self.labels.event_id.shape:
            raise ValueError("one inner fold per training event")

    def __len__(self) -> int:
        return len(self.histories)

    @property
    def event_ids(self) -> np.ndarray:
        return self.labels.event_id

    @property
    def targets(self) -> np.ndarray:
        return self.labels.final_risk

    def inner_splits(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """(fit positions, validation positions) for every inner fold."""
        for fold in np.unique(self.inner_fold):
            held = self.inner_fold == fold
            yield np.flatnonzero(~held), np.flatnonzero(held)

    def subset(self, positions) -> TrainingPartition:
        positions = np.asarray(positions)
        return TrainingPartition(
            tuple(self.histories[i] for i in positions),
            self.labels.take(positions),
            self.inner_fold[positions],
            self.outer_fold,
            self.partition,
        )


# Partitions. Everything is ordered by SHA-256, so it does not depend on any random library.


def _hash_order(event_ids: np.ndarray, key: str) -> np.ndarray:
    digests = [hashlib.sha256(f"{key}|{int(i)}".encode()).digest() for i in event_ids]
    return np.array(sorted(range(len(digests)), key=digests.__getitem__), dtype=np.int64)


def stratified_folds(event_ids, high, count: int, key: str) -> np.ndarray:
    """Fold number per event: sizes and high-event counts each differ by at most one.

    The result depends on the set of events, not on the order they are passed in.
    """
    ids, high = np.asarray(event_ids, dtype=np.int64), np.asarray(high, dtype=bool)
    if ids.shape != high.shape or np.unique(ids).size != ids.size:
        raise ValueError("one class per unique event ID")
    if ids.size < count:
        raise ValueError("fewer events than folds")
    order = _hash_order(ids, key)
    order = np.concatenate([order[high[order]], order[~high[order]]])
    folds = np.empty(ids.size, dtype=np.int64)
    folds[order] = np.arange(ids.size) % count
    return folds


def id_block_folds(event_ids) -> list[np.ndarray]:
    """The five outer test sets of round 2 and 3 (``selector.id_blocks``). Uses IDs only."""
    config = json.loads((ROOT / load_protocol()["outer_folds"]["config"]).read_text("utf-8"))
    cfg = config["id_blocks"]
    folds = [np.sort(id_blocks(event_ids, r, cfg)["test"]) for r in range(cfg["rotations"])]
    check_folds(event_ids, folds)
    return folds


def repeated_folds(event_ids, high, repeat: int) -> list[np.ndarray]:
    """Seeded alternative outer partition number ``repeat`` (class stratified)."""
    protocol = load_protocol()
    count = protocol["repeated_partitions"]["folds"]
    ids = np.asarray(event_ids, dtype=np.int64)
    key = f"{protocol['seeds']['repeated_partitions']}|repeat|{repeat}"
    assigned = stratified_folds(ids, high, count, key)
    folds = [np.sort(ids[assigned == f]) for f in range(count)]
    check_folds(ids, folds)
    return folds


def check_folds(event_ids, folds: Sequence[np.ndarray]) -> None:
    """Outer test sets must be non-empty, disjoint and cover every event."""
    joined = np.concatenate(list(folds))
    if np.unique(joined).size != joined.size:
        raise ValueError("an event is in two outer test sets")
    if set(joined.tolist()) != set(np.asarray(event_ids).tolist()):
        raise ValueError("the outer test sets must cover every event")
    if any(len(fold) == 0 for fold in folds):
        raise ValueError("empty outer test set")


def make_partition(
    development: Population, train_ids, outer_fold: int, partition: str = ID_PARTITION
) -> TrainingPartition:
    """Training population of one outer fold with its four inner folds.

    Only the labels of ``train_ids`` are read.
    """
    protocol = load_protocol()
    positions = development.positions(train_ids)
    labels = development.labels.take(positions)
    key = f"{protocol['seeds']['inner_folds']}|{partition}|{outer_fold}"
    inner = stratified_folds(labels.event_id, labels.high, protocol["inner_folds"]["count"], key)
    histories = tuple(development.histories[i] for i in positions)
    return TrainingPartition(histories, labels, inner, outer_fold, partition)


# Predictions and the candidate interface.


@dataclass(frozen=True)
class Forecast:
    """What a fitted candidate returns, one value per history.

    ``ranking_score`` defaults to ``raw`` (higher is reviewed first) and ``challenge`` to the
    clipped ``raw``.
    """

    raw: np.ndarray
    ranking_score: np.ndarray | None = None
    challenge: np.ndarray | None = None


@dataclass(frozen=True)
class PredictionRecord:
    event_id: int
    outer_fold: int
    procedure: str
    horizon: float  # days before closest approach
    raw_forecast: float
    challenge_forecast: float
    ranking_score: float
    selected_config_id: str
    partition: str = ID_PARTITION
    population: str = "development"


@runtime_checkable
class FittedCandidate(Protocol):
    selected_config_id: str

    def predict(self, histories: Sequence[EventHistory]) -> Forecast: ...


@runtime_checkable
class Candidate(Protocol):
    procedure: str

    def fit(self, train: TrainingPartition, seed: int) -> FittedCandidate:
        """Fit and select using ``train`` alone."""
        ...


class Persistence:
    """The reference procedure: the latest reported risk, unchanged. It learns nothing."""

    procedure = "persistence"
    selected_config_id = "identity"

    def fit(self, train: TrainingPartition, seed: int) -> Persistence:
        return self

    def predict(self, histories: Sequence[EventHistory]) -> Forecast:
        return Forecast(np.array([h.latest_risk for h in histories]))


def make_records(
    histories: Sequence[EventHistory],
    forecast: Forecast,
    outer_fold: int,
    procedure: str,
    selected_config_id: str,
    partition: str = ID_PARTITION,
) -> list[PredictionRecord]:
    raw = np.asarray(forecast.raw, dtype=float)
    ranking = raw if forecast.ranking_score is None else forecast.ranking_score
    challenge = clip_challenge(raw) if forecast.challenge is None else forecast.challenge
    ranking, challenge = np.asarray(ranking, dtype=float), np.asarray(challenge, dtype=float)
    for name, values in (("raw", raw), ("ranking_score", ranking), ("challenge", challenge)):
        if values.shape != (len(histories),) or not np.isfinite(values).all():
            raise ValueError(f"{procedure}: {name} must hold one finite value per event")
    if not np.array_equal(challenge, clip_challenge(challenge)):
        raise ValueError(f"{procedure}: challenge forecasts below -6 must equal -6.001")
    return [
        PredictionRecord(
            event_id=int(history.event_id),
            outer_fold=int(outer_fold),
            procedure=procedure,
            horizon=float(history.horizon_days),
            raw_forecast=float(raw[i]),
            challenge_forecast=float(challenge[i]),
            ranking_score=float(ranking[i]),
            selected_config_id=str(selected_config_id),
            partition=partition,
            population=history.population,
        )
        for i, history in enumerate(histories)
    ]


def run_outer_cv(
    candidate: Candidate,
    development: Population,
    folds: Sequence[np.ndarray] | None = None,
    partition: str = ID_PARTITION,
    seed: int | None = None,
    fitted_out: list | None = None,
) -> list[PredictionRecord]:
    """One prediction per development event, each from a fit that never saw its label.

    ``folds`` defaults to the five ID blocks; pass ``repeated_folds`` with its own
    ``partition`` name for the sensitivity runs. Fitted objects are appended to ``fitted_out``.
    """
    if folds is None:
        if partition != ID_PARTITION:
            raise ValueError("a named alternative partition needs its folds")
        folds = id_block_folds(development.event_ids)
    check_folds(development.event_ids, folds)
    seed = load_protocol()["seeds"]["master"] if seed is None else seed
    records: list[PredictionRecord] = []
    for outer_fold, test_ids in enumerate(folds):
        train_ids = np.setdiff1d(development.event_ids, test_ids)
        train = make_partition(development, train_ids, outer_fold, partition)
        test = [development.histories[i] for i in development.positions(test_ids)]
        with official_labels_forbidden():
            fitted = candidate.fit(train, seed)
            forecast = fitted.predict(test)
        if fitted_out is not None:
            fitted_out.append(fitted)
        records += make_records(
            test,
            forecast,
            outer_fold,
            candidate.procedure,
            fitted.selected_config_id,
            partition,
        )
    return records


def run_official(
    candidate: Candidate,
    development: Population,
    official: Sequence[EventHistory],
    seed: int | None = None,
    fitted_out: list | None = None,
) -> list[PredictionRecord]:
    """Fit on all development events, predict official histories. ``outer_fold`` is -1.

    Takes no official label.
    """
    if any(h.population != "official" for h in official):
        raise ValueError("run_official predicts official histories only")
    if any(h.horizon_days != development.horizon_days for h in official):
        raise ValueError("training and prediction horizons differ")
    seed = load_protocol()["seeds"]["master"] if seed is None else seed
    train = make_partition(development, development.event_ids, -1, "official")
    with official_labels_forbidden():
        fitted = candidate.fit(train, seed)
        forecast = fitted.predict(list(official))
    if fitted_out is not None:
        fitted_out.append(fitted)
    return make_records(
        list(official),
        forecast,
        -1,
        candidate.procedure,
        fitted.selected_config_id,
        "official",
    )


def records_frame(records: Sequence[PredictionRecord]) -> pd.DataFrame:
    names = [f.name for f in fields(PredictionRecord)]
    return pd.DataFrame([asdict(r) for r in records], columns=names)


def records_from_frame(frame: pd.DataFrame) -> list[PredictionRecord]:
    types = {
        "event_id": int,
        "outer_fold": int,
        "procedure": str,
        "horizon": float,
        "raw_forecast": float,
        "challenge_forecast": float,
        "ranking_score": float,
        "selected_config_id": str,
        "partition": str,
        "population": str,
    }
    columns = {name: frame[name].tolist() for name in types}
    return [
        PredictionRecord(**{name: cast(columns[name][i]) for name, cast in types.items()})
        for i in range(len(frame))
    ]


# Split manifest. It records memberships and counts, never a label.


def split_manifest(development: Population, raw_sha256: dict[str, str]) -> dict:
    protocol = load_protocol()
    labels = development.labels
    high_of = dict(zip(labels.event_id.tolist(), labels.high.tolist(), strict=True))
    outer = []
    for fold, test_ids in enumerate(id_block_folds(development.event_ids)):
        train = make_partition(
            development, np.setdiff1d(development.event_ids, test_ids), fold, ID_PARTITION
        )
        order = np.argsort(train.event_ids)
        inner = train.inner_fold[order]
        outer.append(
            {
                "fold": fold,
                "test_events": int(test_ids.size),
                "test_high_risk": int(sum(high_of[i] for i in test_ids.tolist())),
                "test_ids_sha256": ids_digest(test_ids),
                "test_ids": test_ids.tolist(),
                "train_events": len(train),
                "train_ids_sha256": ids_digest(train.event_ids),
                "inner_events": np.bincount(inner).tolist(),
                "inner_high_risk": np.bincount(inner[train.labels.high[order]]).tolist(),
                # One digit per training event, in ascending event-ID order.
                "inner_fold_by_sorted_train_id": "".join(str(v) for v in inner.tolist()),
            }
        )
    repeats = [
        {
            "partition": f"repeat{r:02d}",
            "test_ids_sha256": [
                ids_digest(fold) for fold in repeated_folds(labels.event_id, labels.high, repeat=r)
            ],
        }
        for r in range(protocol["repeated_partitions"]["count"])
    ]
    return {
        "schema": 1,
        "protocol_sha256": content_digest(protocol),
        "raw_sha256": raw_sha256,
        "horizon_days": development.horizon_days,
        "events": len(development),
        "event_ids_sha256": ids_digest(development.event_ids),
        "outer_folds": outer,
        "repeated_partitions": repeats,
    }


def render_manifest(manifest: dict) -> bytes:
    """Stable bytes: sorted keys, one line per leaf list, LF endings."""

    def render(value, indent):
        pad = " " * (indent + 1)
        if isinstance(value, dict):
            items = [f"{json.dumps(k)}: {render(value[k], indent + 1)}" for k in sorted(value)]
            return "{\n" + pad + f",\n{pad}".join(items) + "\n" + " " * indent + "}"
        if isinstance(value, list) and value and isinstance(value[0], dict):
            items = [render(v, indent + 1) for v in value]
            return "[\n" + pad + f",\n{pad}".join(items) + "\n" + " " * indent + "]"
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    return (render(manifest, 0) + "\n").encode("utf-8")
