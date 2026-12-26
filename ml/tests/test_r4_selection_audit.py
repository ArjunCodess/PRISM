"""Reproduce the headline queue decomposition from the frozen event forecasts."""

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
