import json
import subprocess
import sys

import numpy as np
import pytest
from atom_shift import ARTIFACTS, MODELS, OUTPUT, ROOT, analyze, crossover


@pytest.mark.parametrize(
    ("differences", "expected"),
    [
        ((-3, 1), ("interior_crossover", 0.25)),
        ((3, -1), ("interior_crossover", 0.25)),
        ((0, 2), ("endpoint_tie", 1.0)),
        ((2, 0), ("endpoint_tie", 0.0)),
        ((0, 0), ("all_masses_tie", None)),
        ((-1, -1), ("parallel", None)),
        ((-1, -2), ("outside_unit_interval", None)),
        ((np.nan, 0), ("missing_stratum", None)),
    ],
)
def test_crossover(differences, expected):
    assert crossover(*differences) == expected


def test_mixture_uses_paired_event_rows_and_retains_missing_draws():
    y = np.array([-30.0, -10.0])
    forecasts = y[:, None] + [[4, 1, 1, 2], [1, 4, 4, 2]]
    draws = 100
    result = analyze(y, forecasts, draws=draws)
    assert result["observed_atom_mass"] == 0.5
    assert result["empirical_mae"] == result["reconstructed_mae"]
    assert result["empirical_mae"]["decision_hurdle"] == 2.5

    root = result["direct_vs_guarded_crossover"]
    assert root["atom_mass"] == 0.5
    counts = root["bootstrap_status_counts"]
    assert 0 < counts["missing_stratum"] < draws
    assert sum(counts.values()) == draws
    assert root["bootstrap_atom_mass"] == {
        "percentile_95": [0.5, 0.5],
        "valid": counts["interior_crossover"],
        "undefined": counts["missing_stratum"],
    }
    at_atom = result["curve"][-1]["guarded_minus"]
    assert at_atom["direct"]["difference"] == -3
    assert at_atom["old_hurdle"]["difference"] == -1
    assert at_atom["persistence"]["bootstrap"]["percentile_95"] == [0, 0]
    assert 0 < at_atom["persistence"]["bootstrap"]["undefined"] < counts["missing_stratum"]


@pytest.mark.parametrize(("target", "mass"), [(-30.0, 1), (-10.0, 0)])
def test_single_stratum_only_defines_supported_endpoint(target, mass):
    y = np.full(3, target)
    result = analyze(y, np.tile(y[:, None], (1, len(MODELS))), draws=4)
    assert result["observed_atom_mass"] == mass
    assert set(result["reconstructed_mae"].values()) == {0.0}
    root = result["direct_vs_guarded_crossover"]
    assert root["status"] == "missing_stratum"
    assert root["bootstrap_atom_mass"] == {"percentile_95": None, "valid": 0, "undefined": 4}
    for row in result["curve"]:
        assert set(row["mae"].values()) == {0.0 if row["atom_mass"] == mass else None}


def test_cli_replays_every_tracked_esa_split(tmp_path):
    output = tmp_path / "atom_shift.json"
    command = [sys.executable, "ml/src/atom_shift.py", "--output", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    first = output.read_bytes()
    subprocess.run(command, cwd=ROOT, check=True)
    assert output.read_bytes() == first == OUTPUT.read_bytes()

    splits = json.loads(first)["splits"]
    sources = {path.relative_to(ROOT).as_posix() for path in ARTIFACTS.glob("esa*_predictions.npz")}
    assert len(splits) == 6
    assert {split["source"] for split in splits.values()} == sources
    for name, split in splits.items():
        with np.load(ARTIFACTS / f"{name}_predictions.npz", allow_pickle=False) as data:
            y = data["y"]
            assert split["events"] == y.size
            assert split["atom_events"] == np.count_nonzero(y == -30)
            for model in MODELS:
                empirical = np.abs(y - data[model]).mean()
                assert split["reconstructed_mae"][model] == pytest.approx(empirical, rel=1e-12)
