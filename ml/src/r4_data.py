"""Round 4 data access: raw CDMs to truncated histories, with labels kept apart.

Do not build round 4 inputs with ``build_events.build_event_histories``: its event dicts keep
the full history and the target beside the inputs. ``feature_table`` here runs the existing
feature code on truncated histories only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from constants import SNAPSHOT_COLUMNS
from features import event_features
from ingest import (
    load_esa_training,
    load_official_test,
    load_official_test_labels,
    realistic_training_events,
)
from r4_protocol import (
    FORBIDDEN_COLUMNS,
    PRIMARY_HORIZON_DAYS,
    ROOT,
    DevelopmentLabels,
    EvaluationLabels,
    EventHistory,
    Population,
    require_official_access,
)
from validate import validate_cdm_frame

RAW_DIR = ROOT / "data/raw"
RAW_FILES = ("train_data.zip", "test_data.csv", "zenodo_4463683.zip")


def _events(frame: pd.DataFrame):
    """Per event: ID, numeric message values (oldest first), object types and column names."""
    leaked = FORBIDDEN_COLUMNS & set(frame.columns)
    if leaked:
        raise ValueError(f"label columns in a message table: {sorted(leaked)}")
    ordered = frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    columns = tuple(
        name
        for name in ordered.columns
        if name != "event_id" and pd.api.types.is_numeric_dtype(ordered[name])
    )
    values = ordered[list(columns)].to_numpy(dtype=float)
    if "c_object_type" in ordered:
        types = ordered["c_object_type"].fillna("UNKNOWN").astype(str).to_numpy()
    else:
        types = np.full(len(ordered), "UNKNOWN")
    ids = ordered["event_id"].to_numpy()
    bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, ids.size]
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        yield int(ids[start]), values[start:end], types[start:end], columns


def _truncate(event_id, population, horizon_days, values, types, columns) -> EventHistory | None:
    """The only cut between inputs and everything later."""
    seen = int((values[:, columns.index("time_to_tca")] >= horizon_days).sum())
    if not seen:
        return None
    return EventHistory(
        event_id, population, float(horizon_days), columns, values[:seen], tuple(types[:seen])
    )


def population_from_frame(
    frame: pd.DataFrame, horizon_days: float = PRIMARY_HORIZON_DAYS
) -> Population:
    """Development population from a message table that includes the final messages.

    Events without a message at the horizon, or without a later one, are left out.
    """
    histories, ids, targets, times = [], [], [], []
    for event_id, values, types, columns in _events(frame):
        history = _truncate(event_id, "development", horizon_days, values, types, columns)
        if history is None or history.n_messages == len(values):
            continue
        histories.append(history)
        ids.append(event_id)
        targets.append(values[-1, columns.index("risk")])
        times.append(values[-1, columns.index("time_to_tca")])
    if not histories:
        raise ValueError(f"no eligible event at horizon {horizon_days}")
    return Population(tuple(histories), DevelopmentLabels(ids, targets, times))


def official_histories_from_frame(
    frame: pd.DataFrame, horizon_days: float = PRIMARY_HORIZON_DAYS
) -> tuple[EventHistory, ...]:
    """Histories of the released official test inputs. No label is read."""
    if horizon_days < PRIMARY_HORIZON_DAYS:
        raise ValueError("official inputs stop at 2 days before closest approach")
    histories = (
        _truncate(event_id, "official", horizon_days, values, types, columns)
        for event_id, values, types, columns in _events(frame)
    )
    return tuple(h for h in histories if h is not None)


def load_development(
    horizon_days: float = PRIMARY_HORIZON_DAYS, raw_dir: Path = RAW_DIR
) -> Population:
    """The challenge-shaped training events: 8,293 with 66 high at the 2-day horizon."""
    frame = realistic_training_events(load_esa_training(raw_dir))
    return population_from_frame(validate_cdm_frame(frame), horizon_days)


def load_official_histories(
    horizon_days: float = PRIMARY_HORIZON_DAYS, raw_dir: Path = RAW_DIR
) -> tuple[EventHistory, ...]:
    frame = validate_cdm_frame(load_official_test(raw_dir))
    return official_histories_from_frame(frame, horizon_days)


def load_official_labels(*, purpose: str, raw_dir: Path = RAW_DIR) -> EvaluationLabels:
    """Official labels for scoring. ``purpose`` must be ``"evaluation"``.

    Raises ``OfficialLabelError`` while a fit or selection step is running.
    """
    require_official_access(purpose)
    labels = load_official_test_labels(raw_dir).sort_values("event_id")
    return EvaluationLabels(
        labels["event_id"].to_numpy(),
        labels["y"].to_numpy(),
        labels["target_time_to_tca"].to_numpy(),
    )


def align_labels(labels, histories: Sequence[EventHistory]):
    """Labels of exactly these events, in their order (for scoring horizons above 2 days)."""
    position = {int(event_id): i for i, event_id in enumerate(labels.event_id)}
    if any(h.population != labels.population for h in histories):
        raise ValueError("labels and histories come from different populations")
    return labels.take(np.array([position[h.event_id] for h in histories], dtype=np.int64))


def raw_provenance(raw_dir: Path = RAW_DIR) -> dict[str, str]:
    result = {}
    for name in RAW_FILES:
        with (Path(raw_dir) / name).open("rb") as handle:
            result[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def history_digest(histories: Sequence[EventHistory]) -> str:
    """SHA-256 of everything a model can see in these histories."""
    total = hashlib.sha256()
    for h in histories:
        header = (h.event_id, h.population, h.horizon_days, h.columns, h.c_object_type)
        total.update(repr(header).encode())
        total.update(np.ascontiguousarray(h.values).tobytes())
    return total.hexdigest()


def feature_table(histories: Sequence[EventHistory], include_mission: bool = False) -> pd.DataFrame:
    """The round 1 features of each truncated history, without any target column."""
    rows = []
    for history in histories:
        frame = history.to_frame()
        event = {
            "history": frame,
            "snapshot": frame.iloc[-1],
            "y": np.nan,
            "cutoff_days": history.horizon_days,
        }
        row = event_features(event, include_mission=include_mission)
        del row["y"]
        rows.append(row)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


# Synthetic fixture, so that other packages can be developed without the ESA files.


def synthetic_cdm_frame(n_events: int = 400, seed: int = 0) -> pd.DataFrame:
    """A small invented CDM table with the columns the feature code reads.

    Roughly one event in twelve ends high and many sit at the -30 floor. The numbers carry no
    physical meaning and no result computed on them says anything about the ESA data.
    """
    rng = np.random.default_rng(seed)
    extra = [name for name in SNAPSHOT_COLUMNS if name not in ("c_object_type", "time_to_tca")]
    covariances = ["t_position_covariance_det", "c_position_covariance_det"]
    rows = []
    for event_id in range(n_events):
        kind = rng.random()
        level = -30.0 if kind < 0.45 else rng.uniform(-12, -7)
        if kind >= 0.9:
            level = rng.uniform(-6.5, -4.5)
        drift = 0.0 if level == -30.0 else rng.normal(0, 0.6)
        before = int(rng.integers(1, 6))
        times = np.r_[
            np.sort(rng.uniform(2.0, 7.0, before))[::-1],
            np.sort(rng.uniform(0.05, 0.95, int(rng.integers(1, 3))))[::-1],
        ]
        object_type = str(rng.choice(["DEBRIS", "PAYLOAD", "ROCKET BODY", "UNKNOWN"]))
        for time in times:
            risk = level
            if level != -30.0:
                risk = min(level + drift * (2.0 - time) / 2 + rng.normal(0, 0.25), -2.0)
            row = {name: float(rng.uniform(1.0, 100.0)) for name in extra + covariances}
            row |= {"event_id": event_id, "time_to_tca": float(time), "risk": float(risk)}
            row |= {"mission_id": float(event_id % 5 + 1), "c_object_type": object_type}
            rows.append(row)
    return pd.DataFrame(rows)


def synthetic_population(
    n_events: int = 400, seed: int = 0, horizon_days: float = PRIMARY_HORIZON_DAYS
) -> Population:
    return population_from_frame(synthetic_cdm_frame(n_events, seed), horizon_days)
