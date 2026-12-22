"""Check that a refit surfaces both numerical and structural divergence."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import refit_compare
from refit_compare import MEMBERS, ZENODO, compare_outputs, prepare_inputs, sha256, source_hashes


@pytest.fixture
def prediction_archives(tmp_path):
    reference, refit = tmp_path / "reference", tmp_path / "refit"
    for directory in (reference, refit):
        directory.mkdir()

    def write(
        directory,
        *,
        score=-6.25,
        prediction_key="decision_hurdle",
        event_id=1,
        target=-6.0,
        compressed=True,
    ):
        arrays = {
            "event_id": np.array([event_id]),
            "y": np.array([target]),
            prediction_key: np.array([score]),
        }
        save = np.savez_compressed if compressed else np.savez
        save(directory / "esa_seed42_test_predictions.npz", **arrays)
        (directory / "esa_seed42.json").write_text(
            json.dumps(
                {
                    "selection": {
                        "decision_parameters": [0.5, 1.0, True],
                        "old_mae_threshold": 0.5,
                    },
                    "evaluations": {
                        "test": {"models": {"decision_hurdle": {"mae": abs(score - target)}}}
                    },
                }
            ),
            encoding="utf-8",
        )

    write(reference)
    return reference, refit, write


def test_changed_value_reports_delta_and_high_calls(prediction_archives):
    reference, refit, write = prediction_archives
    write(refit, score=-5.875)
    report = compare_outputs(reference, [refit], -6.0)
    result = next(iter(report["archives"].values()))
    assert report["errors"] == []
    assert result["level"] == "different"
    assert result["array_differences"]["decision_hurdle"]["max_abs_difference"] == 0.375
    assert result["selected_policy_matches"]
    assert result["high_calls_match_by_model"] == {"decision_hurdle": False}
    assert result["metric_changes"]["/models/decision_hurdle/mae"]["delta"] == -0.125


def test_repacked_archive_has_equal_arrays(prediction_archives):
    reference, refit, write = prediction_archives
    write(refit, compressed=False)
    report = compare_outputs(reference, [refit], -6.0)
    assert report["errors"] == []
    assert report["levels"] == {"arrays equal": 1}


def test_missing_archive_is_an_error(prediction_archives):
    reference, refit, _ = prediction_archives
    report = compare_outputs(reference, [refit], -6.0)
    assert report["compared_archives"] == 0
    assert report["errors"] == ["missing archive: esa_seed42_test_predictions.npz"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"prediction_key": "renamed"}, "array names differ"),
        ({"event_id": 2}, "event_id differs"),
        ({"target": -7.0}, "y differs"),
    ],
)
def test_incompatible_archives_are_errors(prediction_archives, change, message):
    reference, refit, write = prediction_archives
    write(refit, **change)
    report = compare_outputs(reference, [refit], -6.0)
    assert report["levels"] == {"different": 1}
    assert any(message in error for error in report["errors"])


@pytest.mark.parametrize("wrong_file", [ZENODO, "train_data.zip", "test_data.csv"])
def test_wrong_raw_hash_is_rejected(tmp_path, wrong_file):
    bundle = tmp_path / ZENODO
    inputs = {"train_data.zip": b"train data", "test_data.csv": b"test data"}
    with ZipFile(bundle, "w") as archive:
        for name, content in inputs.items():
            archive.writestr(f"{MEMBERS}/{name}", content)

    expected = {ZENODO: sha256(bundle)}
    for name, content in inputs.items():
        source = tmp_path / name
        source.write_bytes(content)
        expected[name] = sha256(source)
    expected[wrong_file] = "0" * 64

    with pytest.raises(ValueError, match=f"SHA-256 mismatch for .*{wrong_file}"):
        prepare_inputs(tmp_path / "work", expected, bundle)


def test_normalized_source_hashes_ignore_crlf_but_raw_hashes_preserve_it(tmp_path):
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"first\nsecond\n")
    crlf.write_bytes(b"first\r\nsecond\r\n")

    raw, normalized = source_hashes({"lf": lf, "crlf": crlf})

    assert raw == {"lf": sha256(lf), "crlf": sha256(crlf)}
    assert raw["lf"] != raw["crlf"]
    assert normalized == {"lf": raw["lf"], "crlf": raw["lf"]}


@pytest.fixture
def cli_report(monkeypatch, tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "esa_test_predictions.npz").touch()
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "redraw_seeds": [],
                "simulation": {"mechanisms": [], "floor_rates": [], "drift": []},
                "bootstrap": 10,
                "high_threshold": -6,
            }
        ),
        encoding="utf-8",
    )
    bundle = tmp_path / ZENODO
    bundle.write_bytes(b"invalid ZIP")
    (reference / "input_provenance.json").write_text(
        json.dumps({ZENODO: sha256(bundle)}), encoding="utf-8"
    )
    report = tmp_path / "report.json"
    monkeypatch.setattr(refit_compare, "CONFIG", config)
    monkeypatch.setattr(refit_compare, "REFERENCE", reference)
    monkeypatch.setattr(
        sys, "argv", ["refit_compare.py", "--zenodo-zip", str(bundle), "--report", str(report)]
    )
    return report


def test_invalid_input_zip_writes_failure_report(cli_report):
    assert refit_compare.main() == 1

    report = json.loads(cli_report.read_text(encoding="utf-8"))
    assert report["failure"]["stage"] == "input_archive"
    assert report["failure"]["type"] == "BadZipFile"
    assert report["command"] == [sys.executable, *sys.argv]
    assert report["seeds"] == []


def test_fit_exception_writes_failure_report(monkeypatch, tmp_path, cli_report):
    def fit(dataset, *_):
        if dataset == "esa":
            raise RuntimeError("model fit failed")

    monkeypatch.setattr(refit_compare, "prepare_inputs", lambda *_: (tmp_path, {}))
    monkeypatch.setattr(refit_compare, "fit", fit)
    monkeypatch.setattr(refit_compare, "ProcessPoolExecutor", ThreadPoolExecutor)
    cli_report.write_text('{"stale": true}', encoding="utf-8")

    assert refit_compare.main() == 1

    report = json.loads(cli_report.read_text(encoding="utf-8"))
    assert report["failure"] == {
        "stage": "fit",
        "type": "RuntimeError",
        "message": "model fit failed",
        "dataset": "esa",
    }
    assert "stale" not in report
