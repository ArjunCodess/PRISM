import dataclasses
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import r4_data
import r4_metrics as M
import r4_protocol as P
from build_events import build_event_histories
from features import build_feature_table

real_data = pytest.mark.skipif(
    not all((r4_data.RAW_DIR / name).is_file() for name in r4_data.RAW_FILES),
    reason="needs the raw ESA files",
)


@pytest.fixture(scope="module")
def frame():
    return r4_data.synthetic_cdm_frame(120, seed=4)


def _mutate_after(frame, horizon):
    """Change every numeric field of every later message, and add one more of them."""
    rng = np.random.default_rng(0)
    changed = frame.copy()
    later = changed["time_to_tca"] < horizon
    for name in changed.columns.drop(["event_id", "time_to_tca", "c_object_type"]):
        changed.loc[later, name] = rng.uniform(-20, -1, int(later.sum()))
    changed.loc[later, "c_object_type"] = "PAYLOAD"
    extra = changed[later].groupby("event_id").head(1).assign(time_to_tca=0.001, risk=-2.0)
    return pd.concat([changed, extra], ignore_index=True)


def test_histories_hold_nothing_after_the_horizon(frame):
    population = r4_data.population_from_frame(frame)
    names = {field.name for field in dataclasses.fields(P.EventHistory)}
    assert names == {
        "event_id",
        "population",
        "horizon_days",
        "columns",
        "values",
        "c_object_type",
    }
    for history, target_time in zip(
        population.histories, population.labels.target_time_to_tca, strict=True
    ):
        assert not P.FORBIDDEN_COLUMNS & set(history.columns)
        assert history.time_to_tca.min() >= 2.0 > target_time
        # A copy, so the array has no parent that still holds the later rows.
        assert history.values.base is None and not history.values.flags.writeable
        with pytest.raises(ValueError):
            history.values[0, 0] = 1.0
        table = history.to_frame()
        table.loc[0, "risk"] = 0.0
        assert history.risk[0] != 0.0


def test_mutating_later_messages_cannot_change_model_inputs(frame):
    before = r4_data.population_from_frame(frame)
    after = r4_data.population_from_frame(_mutate_after(frame, 2.0))
    assert r4_data.history_digest(before.histories) == r4_data.history_digest(after.histories)
    pd.testing.assert_frame_equal(
        r4_data.feature_table(before.histories), r4_data.feature_table(after.histories)
    )
    forecasts = [P.Persistence().predict(p.histories).raw for p in (before, after)]
    assert np.array_equal(*forecasts)
    assert not np.array_equal(before.labels.final_risk, after.labels.final_risk)


def test_mutating_an_input_message_changes_the_digest(frame):
    changed = frame.copy()
    index = changed.index[changed["time_to_tca"] >= 2.0][0]
    changed.loc[index, "miss_distance"] += 1
    digests = [
        r4_data.history_digest(r4_data.population_from_frame(f).histories) for f in (frame, changed)
    ]
    assert digests[0] != digests[1]


def test_boundary_message_is_an_input():
    rows = pd.DataFrame(
        {
            "event_id": [1, 1, 1],
            "time_to_tca": [3.0, 2.0, np.nextafter(2.0, 0)],
            "risk": [-9.0, -8.0, -5.0],
        }
    )
    population = r4_data.population_from_frame(rows)
    assert population.histories[0].risk.tolist() == [-9.0, -8.0]
    assert population.labels.final_risk.tolist() == [-5.0]
    assert population.labels.high.tolist() == [True]
    # No later message means no target.
    with pytest.raises(ValueError, match="no eligible event"):
        r4_data.population_from_frame(rows.iloc[:2])


def test_label_columns_are_rejected(frame):
    with pytest.raises(ValueError, match="label columns"):
        r4_data.population_from_frame(frame.assign(true_risk=-5.0))
    with pytest.raises(ValueError, match="forbidden"):
        P.EventHistory(1, "development", 2.0, ("time_to_tca", "y"), [[3.0, 1.0]], ("UNKNOWN",))
    with pytest.raises(ValueError, match="later than the horizon"):
        P.EventHistory(1, "development", 2.0, ("time_to_tca",), [[1.0]], ("UNKNOWN",))


def test_earlier_horizon_truncates_further(frame):
    near, far = (r4_data.population_from_frame(frame, h) for h in (2.0, 4.0))
    assert set(far.event_ids) <= set(near.event_ids)
    assert all(h.time_to_tca.min() >= 4.0 and h.horizon_days == 4.0 for h in far.histories)
    with pytest.raises(ValueError):
        r4_data.official_histories_from_frame(frame, 1.0)


def test_feature_table_matches_the_round1_features(frame):
    population = r4_data.population_from_frame(frame)
    ours = r4_data.feature_table(population.histories)
    theirs = build_feature_table(build_event_histories(frame))
    assert "y" not in ours.columns
    assert np.array_equal(theirs["y"], population.labels.final_risk)
    pd.testing.assert_frame_equal(
        ours, theirs.drop(columns="y")[list(ours.columns)], check_dtype=False, check_exact=True
    )


def test_synthetic_fixture_is_seeded_and_usable():
    first, again = (r4_data.synthetic_population(300, seed=7) for _ in range(2))
    assert r4_data.history_digest(first.histories) == r4_data.history_digest(again.histories)
    assert np.array_equal(first.labels.final_risk, again.labels.final_risk)
    assert len(first) == 300 and first.labels.high.sum() > 5
    assert (first.labels.final_risk == -30.0).any()
    assert max(h.n_messages for h in first.histories) > 1


@pytest.fixture(scope="module")
def development():
    return r4_data.load_development()


@real_data
def test_real_cohort_and_persistence_references(development):
    assert len(development) == 8293
    assert int(development.labels.high.sum()) == 66
    folds = P.id_block_folds(development.event_ids)
    assert sum(f.size for f in folds) == np.unique(np.concatenate(folds)).size == 8293
    records = P.run_outer_cv(P.Persistence(), development)
    local = M.score_records(records, development.labels)["persistence"]
    assert round(local["esa_loss"], 3) == 0.804
    official = r4_data.load_official_histories()
    labels = r4_data.align_labels(r4_data.load_official_labels(purpose="evaluation"), official)
    assert (len(official), int(labels.high.sum())) == (2167, 150)
    transfer = M.score_records(P.run_official(P.Persistence(), development, official), labels)
    assert round(transfer["persistence"]["esa_loss"], 3) == 0.694


@real_data
def test_prepare_check_passes(tmp_path):
    script = str(P.ROOT / "scripts/r4_prepare.py")
    done = subprocess.run(
        [sys.executable, script, "--check"], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "checked" in done.stdout
