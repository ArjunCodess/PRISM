"""Check the seed-ensemble audit: averaging, frozen policy, label use and replay."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_audit as ea

CFG = json.loads((ROOT / "experiments/fmts_review.json").read_text(encoding="utf-8"))
N_SEEDS = 20


def synthetic_archive(rng_seed=0, n_seeds=N_SEEDS, sizes=(60, 50, 70)):
    """Small archive with the fit stage's layout; seeds 42..51 and 1042..1051."""
    rng = np.random.default_rng(rng_seed)
    seeds = np.asarray(ea.SEEDS)[:n_seeds]
    arrays = {"seeds": seeds}
    for split, n in zip(ea.SPLITS, sizes, strict=True):
        floor = rng.random(n) < 0.3
        y = np.where(floor, -30.0, -rng.gamma(2.0, 3.0, n).clip(0, 29.0))
        risk = np.clip(y + rng.normal(0, 4, n), -30, 0)
        arrays[f"{split}_event_id"] = np.arange(n)
        arrays[f"{split}_y"] = y
        arrays[f"{split}_risk"] = risk
        arrays[f"{split}_probability"] = np.clip(
            floor + rng.normal(0, 0.35, (n_seeds, n)), 0.001, 0.999
        )
        arrays[f"{split}_conditional"] = np.clip(y + rng.normal(0, 3, (n_seeds, n)), -30, 0)
    policies = []
    for i in range(n_seeds):
        params = ea.select_policy(
            arrays["validation_probability"][i],
            arrays["validation_conditional"][i],
            arrays["validation_risk"],
            arrays["validation_y"],
            CFG,
        )
        policies.append(params)
        for split in ea.SPLITS:
            arrays[f"{split}_selected"] = arrays.get(
                f"{split}_selected", np.empty((n_seeds, len(arrays[f"{split}_y"])))
            )
            arrays[f"{split}_selected"][i] = ea.apply_policy(
                arrays[f"{split}_probability"][i],
                arrays[f"{split}_conditional"][i],
                arrays[f"{split}_risk"],
                params,
                CFG,
            )
    arrays["policy"] = np.asarray(policies, dtype=float)
    arrays["fit_metadata"] = np.asarray(json.dumps({"note": "synthetic"}))
    return arrays


def test_seed_set_matches_fit_sensitivity_and_sizes():
    assert len(ea.SEEDS) == len(set(ea.SEEDS)) == 20
    assert set(ea.SEEDS) == set(range(42, 52)) | set(range(1042, 1052))
    assert ea.SIZES == (1, 5, 10, 20)


def test_fit_inputs_strip_test_and_official_labels_only():
    frame = pd.DataFrame({"event_id": [1, 2], "y": [-30.0, -3.0], "risk": [-9.0, -4.0]})
    parts = {
        name: frame.copy() for name in ("train", "validation", "calibration", "test", "official")
    }
    inputs = ea.fit_inputs(parts)
    assert set(inputs) == {"train", "validation", "test", "official"}
    assert "y" in inputs["train"] and "y" in inputs["validation"]
    assert "y" not in inputs["test"] and "y" not in inputs["official"]
    assert "y" in parts["test"]  # the caller's frames, kept for reporting, are untouched


def test_policy_grid_matches_frozen_candidate_order():
    grid = ea.policy_grid(CFG)
    assert len(grid) == 7 * 5 * 2
    assert grid[:3] == [(0.05, 0.0, False), (0.05, 0.0, True), (0.05, 0.25, False)]


def test_apply_policy_matches_hand_computation():
    probability = np.array([0.9, 0.1, 0.9, 0.1])
    conditional = np.array([-10.0, -10.0, -10.0, -10.0])
    risk = np.array([-20.0, -20.0, -4.0, -4.0])
    # threshold 0.5: floor calls -30 where p >= 0.5, else conditional; blend 0.5 with risk.
    plain = ea.apply_policy(probability, conditional, risk, (0.5, 0.5, False), CFG)
    assert plain.tolist() == [-25.0, -15.0, -17.0, -7.0]
    guarded = ea.apply_policy(probability, conditional, risk, (0.5, 0.5, True), CFG)
    assert guarded.tolist() == [-25.0, -15.0, -4.0, -4.0]  # risk >= -6 is passed through


def test_single_seed_ensemble_equals_that_seeds_saved_decisions():
    arrays = synthetic_archive()
    fixed = ea.as_policy(arrays["policy"][0])
    row = ea.evaluate_ensemble(arrays, (3,), CFG, fixed)["reselected"]
    assert row["policy"] == ea.as_policy(arrays["policy"][3])
    for split in ea.SPLITS:
        expected = ea.metrics(arrays[f"{split}_y"], arrays[f"{split}_selected"][3], CFG)
        assert row["splits"][split] == expected


def test_ensemble_averages_probability_and_conditional_before_policy():
    arrays = synthetic_archive()
    members = (0, 4, 9)
    means = ea.ensemble_means(arrays, members)
    for split in ea.SPLITS:
        probability, conditional = means[split]
        assert np.allclose(probability, arrays[f"{split}_probability"][list(members)].mean(axis=0))
        assert np.allclose(conditional, arrays[f"{split}_conditional"][list(members)].mean(axis=0))
    # Averaging identical members changes nothing relative to one member.
    duplicated = {k: v for k, v in arrays.items()}
    for split in ea.SPLITS:
        for field in ("probability", "conditional"):
            duplicated[f"{split}_{field}"] = np.repeat(arrays[f"{split}_{field}"][:1], 4, axis=0)
    fixed = ea.as_policy(arrays["policy"][0])
    assert ea.evaluate_ensemble(duplicated, (0, 1, 2, 3), CFG, fixed) == ea.evaluate_ensemble(
        duplicated, (2,), CFG, fixed
    )


def test_selection_uses_validation_labels_only():
    arrays = synthetic_archive()
    base = ea.evaluate_ensemble(arrays, (0, 1, 2), CFG, (0.95, 1.0, True))
    rng = np.random.default_rng(1)
    tampered = dict(arrays)
    for split in ("test", "official"):
        tampered[f"{split}_y"] = rng.permutation(arrays[f"{split}_y"])
    changed = ea.evaluate_ensemble(tampered, (0, 1, 2), CFG, (0.95, 1.0, True))
    for mode in ("reselected", "fixed_policy"):
        assert changed[mode]["policy"] == base[mode]["policy"]
    assert (
        changed["reselected"]["splits"]["validation"] == base["reselected"]["splits"]["validation"]
    )
    assert changed["reselected"]["splits"]["test"] != base["reselected"]["splits"]["test"]


def test_fixed_policy_mode_applies_the_given_policy_unchanged():
    arrays = synthetic_archive()
    rows = ea.evaluate_ensemble(arrays, (0, 1), CFG, (0.7, 0.25, False))
    assert rows["fixed_policy"]["policy"] == (0.7, 0.25, False)


def test_subsets_are_deterministic_distinct_and_sized():
    first = ea.subsets_for(5, N_SEEDS, np.random.default_rng(ea.SUBSET_RNG_SEED))
    second = ea.subsets_for(5, N_SEEDS, np.random.default_rng(ea.SUBSET_RNG_SEED))
    assert first == second
    assert len(first) == len(set(first)) == ea.RANDOM_SUBSETS
    assert all(len(s) == 5 and len(set(s)) == 5 and s == tuple(sorted(s)) for s in first)
    assert ea.subsets_for(1, N_SEEDS, None) == [(i,) for i in range(N_SEEDS)]
    assert ea.subsets_for(N_SEEDS, N_SEEDS, None) == [tuple(range(N_SEEDS))]
    assert ea.disjoint_blocks(5, 20) == [tuple(range(i, i + 5)) for i in (0, 5, 10, 15)]


def test_persistence_comparison_counts_improved_tied_worsened_and_infinite():
    assert ea.compare_to_persistence(0.5, 0.6) == -1
    assert ea.compare_to_persistence(0.6, 0.6) == 0
    assert ea.compare_to_persistence(0.7, 0.6) == 1
    assert ea.compare_to_persistence(None, 0.6) == 1


def test_summary_counts_and_policy_stability():
    persistence = {
        s: {"esa_loss": 1.0, "mae": 5.0, "nonfloor_mae": 4.0, "high_calls": 10} for s in ea.SPLITS
    }

    def row(loss, policy):
        splits = {
            s: {"esa_loss": loss, "mae": 4.0, "nonfloor_mae": 3.0, "high_calls": 10}
            for s in ea.SPLITS
        }
        return {"reselected": {"policy": policy, "splits": splits}}

    a, b = (0.95, 1.0, True), (0.3, 0.75, True)
    rows = [row(0.9, a), row(1.0, a), row(1.1, b), row(None, a)]
    summary = ea.summarize(rows, persistence, "reselected")
    official = summary["official"]
    assert official["esa_loss_vs_persistence"] == {"improved": 1, "tied": 1, "worsened": 2}
    assert official["mae_beats_persistence"] == 4
    assert official["esa_loss"]["min"] == 0.9 and official["esa_loss"]["max"] == 1.1
    stability = summary["policy_selection"]
    assert stability["distinct_policies"] == 2
    assert stability["modal_policy_share"] == 0.75
    assert stability["modal_policy"] == ea.policy_label(a)


def test_replay_checks_detect_tampered_saved_decisions():
    arrays = synthetic_archive()
    fixed = ea.as_policy(arrays["policy"][0])
    singles = [ea.evaluate_ensemble(arrays, (i,), CFG, fixed) for i in range(N_SEEDS)]
    assert ea.replay_checks(arrays, CFG, singles)["all_equal"]
    arrays["official_selected"][5, 0] += 1.0
    result = ea.replay_checks(arrays, CFG, singles)
    assert not result["all_equal"]
    assert result["mismatched_seeds"] == [int(arrays["seeds"][5])]


def test_replay_report_is_byte_reproducible_and_archive_roundtrips(tmp_path):
    arrays = synthetic_archive()
    archive = tmp_path / "archive.npz"
    np.savez_compressed(archive, **arrays)
    loaded = ea.load_archive(archive)
    assert ea.content_sha256(loaded) == ea.content_sha256(arrays)
    outputs = []
    for name in ("one.json", "two.json"):
        report = ea.build_report(loaded, CFG, tmp_path / "missing_fit_sensitivity.json")
        ea.write_json(tmp_path / name, report)
        outputs.append((tmp_path / name).read_bytes())
    assert outputs[0] == outputs[1]
    report = json.loads(outputs[0])
    assert report["replay_checks"]["all_equal"]
    assert report["cross_check_fit_sensitivity"] == {"available": False}
    groups = report["ensemble_size_groups"]
    assert set(groups) == {
        "k=1_all_seeds",
        "k=5_random_subsets",
        "k=10_random_subsets",
        "k=20_full",
    }
    assert groups["k=1_all_seeds"]["reselected"]["n_ensembles"] == N_SEEDS
    assert groups["k=5_random_subsets"]["reselected"]["n_ensembles"] == ea.RANDOM_SUBSETS
    assert groups["k=20_full"]["reselected"]["n_ensembles"] == 1
    assert set(report["disjoint_blocks"]) == {"k=5_disjoint_blocks", "k=10_disjoint_blocks"}


def test_cli_replay_writes_report_and_exit_code(tmp_path):
    archive = tmp_path / "archive.npz"
    np.savez_compressed(archive, **synthetic_archive())
    out = tmp_path / "report.json"
    assert ea.main(["replay", "--archive", str(archive), "--report", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == ea.SCHEMA


TRACKED_ARCHIVE = ROOT / "ml/artifacts/ensemble/esa_seed42.npz"
TRACKED_REPORT = ROOT / "experiments/ensemble_audit.json"


@pytest.mark.skipif(
    not (TRACKED_ARCHIVE.is_file() and TRACKED_REPORT.is_file()),
    reason="tracked ensemble archive or report not present",
)
def test_tracked_report_replays_byte_for_byte_from_tracked_archive(tmp_path):
    arrays = ea.load_archive(TRACKED_ARCHIVE)
    assert arrays["seeds"].tolist() == list(ea.SEEDS)
    out = tmp_path / "replayed.json"
    ea.write_json(out, ea.build_report(arrays, CFG))
    assert out.read_bytes() == TRACKED_REPORT.read_bytes()
    report = json.loads(TRACKED_REPORT.read_text(encoding="utf-8"))
    assert report["replay_checks"]["all_equal"]
    assert report["archive"]["content_sha256"] == ea.content_sha256(arrays)
    if report["cross_check_fit_sensitivity"]["available"]:
        assert report["cross_check_fit_sensitivity"]["max_abs_official_esa_loss_diff"] == 0.0
