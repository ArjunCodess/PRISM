"""Reproduce the headline queue decomposition from the frozen event forecasts."""

import json
import statistics
from pathlib import Path

import pytest

from scripts.audit_r4_selection import audit


def test_saved_queue_decomposition_and_timing():
    report = audit()
    dev, official = report["development"], report["official"]
    assert (dev["alerts"], dev["slots"]) == (308, 415)
    assert all(alerts <= slots for alerts, slots in dev["alerts_and_slots_by_fold"].values())
    assert dev["review_rankings"]["persistence"]["found"] == 53
    assert dev["review_rankings"]["history_ranking"]["found"] == 51
    assert (official["alerts"], official["slots"]) == (178, 109)
    assert official["review_rankings"] == {
        "persistence": {"found": 70, "already_alerted": 70, "previously_unalerted": 0},
        "snapshot_model": {"found": 80, "already_alerted": 80, "previously_unalerted": 0},
        "history_ranking": {"found": 84, "already_alerted": 81, "previously_unalerted": 3},
    }
    assert official["history_minus_persistence"] == {
        "found": 14,
        "already_alerted": 11,
        "previously_unalerted": 3,
    }
    assert (dev["negative_target_time"], dev["negative_target_time_high"]) == (331, 5)
    assert (official["negative_target_time"], official["negative_target_time_high"]) == (97, 10)
    assert dev["losses"]["ordered_shuffled_s12"]["all"] == pytest.approx(0.9492987373)
    assert dev["losses"]["unordered_history"]["all"] == pytest.approx(0.9599309829)
    assert dev["found_nonnegative_target_time"] == {
        "persistence": 51,
        "snapshot_model": 48,
        "history_ranking": 48,
    }
    assert official["found_nonnegative_target_time"] == {
        "persistence": 66,
        "snapshot_model": 76,
        "history_ranking": 80,
    }
    primary = ("persistence", "tuned_cascade", "ordered_history")
    for population, ordering in ((dev, primary), (official, (*primary[1:], primary[0]))):
        for subset in ("all", "nonnegative_target_time"):
            assert (
                tuple(sorted(primary, key=lambda name: population["losses"][name][subset]))
                == ordering
            )


ROOT = Path(__file__).resolve().parents[2]


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def assert_close(actual, recorded, where="report"):
    if isinstance(recorded, dict):
        assert set(actual) == set(recorded), where
        for key in recorded:
            assert_close(actual[key], recorded[key], f"{where}.{key}")
    elif isinstance(recorded, list):
        assert len(actual) == len(recorded), where
        for i, (a, r) in enumerate(zip(actual, recorded)):
            assert_close(a, r, f"{where}[{i}]")
    else:
        assert actual == pytest.approx(recorded, abs=1e-9), where


def test_committed_audit_is_what_the_script_computes():
    assert_close(json.loads(json.dumps(audit())), load("experiments/r4/selection_audit.json"))


def test_repeated_refits_support_the_stated_spread():
    report = load("experiments/r4/history_refits.json")
    runs = report["partitions"]
    assert [run["repeat"] for run in runs] == list(range(20))
    h2 = [run["loss"]["ordered_history"] - run["loss"]["tuned_cascade"] for run in runs]
    h3 = [
        run["positives_found"]["ordered_history"] - run["positives_found"]["persistence"]
        for run in runs
    ]
    for values, key in ((h2, "h2_loss_delta"), (h3, "h3_found_delta")):
        assert_close(
            {
                "min": min(values),
                "median": statistics.median(values),
                "max": max(values),
                "sample_sd": statistics.stdev(values),
                "negative": sum(v < 0 for v in values),
                "positive": sum(v > 0 for v in values),
                "zero": sum(v == 0 for v in values),
            },
            report["spread"][key],
            key,
        )
    # The refitted comparator agrees with the original cascade package on every partition.
    original = load("experiments/r4/cascade.json")["repeated_partitions"]["procedures"]
    assert [run["loss"]["tuned_cascade"] for run in runs] == pytest.approx(
        original["tuned_cascade"]["pooled_loss"], abs=1e-9
    )
    assert sum(run["loss"]["ordered_history"] > run["loss"]["persistence"] for run in runs) == 19

    spread2, spread3 = report["spread"]["h2_loss_delta"], report["spread"]["h3_found_delta"]
    stated = (
        f"ranged from $-{-spread2['min']:.3f}$ to $+{spread2['max']:.3f}$",
        f"median $+{spread2['median']:.3f}$, sample SD {spread2['sample_sd']:.3f}",
        f"history in {spread2['negative']} partitions",
        f"ranged from $-{-spread3['min']:.0f}$ to $+{spread3['max']:.0f}$ high events",
        f"sample SD {spread3['sample_sd']:.2f}",
        f"fewer in {spread3['negative']}",
    )
    for name in ("main", "supplement", "workshop4", "conference"):
        text = (ROOT / f"paper/{name}.tex").read_text(encoding="utf-8")
        missing = [phrase for phrase in stated if phrase not in text]
        assert not missing, (name, missing)
