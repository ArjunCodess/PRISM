import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import r4_provenance as prov

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = (prov.PROTOCOL, prov.SPLITS, *prov.PINNED_INPUTS)
PREDICTIONS = "ml/artifacts/r4/demo/predictions.npz"


def put(root: Path, rel: str, content) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_bytes(content.encode("utf-8"))
    else:
        path.write_bytes(content)
    return path


def arrays(root: Path, rel: str, **values) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
    return path


def predictions(**changes) -> dict:
    values = {
        "event_id": np.arange(40),
        "outer_fold": np.repeat([0, 1], 20),
        "challenge_forecast": np.where(np.arange(40) % 10 == 0, -5.0, -6.001),
        "ranking_score": np.linspace(-30, -5, 40),
        "final_risk": np.linspace(-29, -4, 40),
    }
    return values | changes


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    for rel in CONTRACT:
        put(root, rel, (ROOT / rel).read_bytes())
    arrays(root, PREDICTIONS, **predictions())
    put(root, "experiments/r4/demo.json", '{"selected_config_id": "a", "loss": 0.5}\n')
    put(root, "experiments/r4/demo_config.json", '{"grid": [1, 2]}\n')
    prov.write_index(root)
    return root


def failures(root: Path, strict: bool = True) -> str:
    return "\n".join(prov.verify(root, strict)[0])


def test_untouched_tree_passes_and_the_index_is_canonical(repo):
    assert prov.verify(repo, strict=True) == ([], [])
    first = (repo / prov.INDEX_PATH).read_bytes()
    prov.write_index(repo)
    assert (repo / prov.INDEX_PATH).read_bytes() == first
    files = json.loads(first)["files"]
    assert files[PREDICTIONS]["kind"] == "predictions"
    assert files[prov.SPLITS]["kind"] == "split"
    assert set(files[PREDICTIONS]["arrays"]) == set(predictions())


@pytest.mark.parametrize(
    "name, value",
    [
        ("final_risk", np.where(np.arange(40) == 3, -5.0, np.linspace(-29, -4, 40))),
        ("challenge_forecast", np.full(40, -6.001)),
        ("outer_fold", np.repeat([1, 0], 20)),
    ],
)
def test_a_modified_label_prediction_or_fold_fails(repo, name, value):
    arrays(repo, PREDICTIONS, **predictions(**{name: value}))
    message = failures(repo, strict=False)
    assert f"modified: {PREDICTIONS} (arrays: {name})" in message


def test_one_bit_in_one_prediction_fails(repo):
    scores = predictions()["ranking_score"]
    scores[7] = np.nextafter(scores[7], 0)
    arrays(repo, PREDICTIONS, **predictions(ranking_score=scores))
    assert "ranking_score" in failures(repo, strict=False)


def test_rewriting_the_same_arrays_is_not_a_change(repo):
    np.savez(repo / PREDICTIONS, **predictions())  # uncompressed: other bytes, same arrays
    assert prov.verify(repo, strict=True) == ([], [])


def test_line_endings_are_not_a_change_but_values_are(repo):
    report = repo / "experiments/r4/demo.json"
    report.write_bytes(report.read_bytes().replace(b"\n", b"\r\n"))
    assert prov.verify(repo, strict=True) == ([], [])
    report.write_bytes(report.read_bytes().replace(b'"a"', b'"b"'))
    assert "modified: experiments/r4/demo.json" in failures(repo, strict=False)


def test_a_modified_config_or_removed_file_fails(repo):
    put(repo, "experiments/r4/demo_config.json", '{"grid": [1, 3]}\n')
    (repo / PREDICTIONS).unlink()
    message = failures(repo, strict=False)
    assert "modified: experiments/r4/demo_config.json" in message
    assert f"missing: {PREDICTIONS}" in message


def test_strict_rejects_files_that_are_not_indexed(repo):
    put(repo, "experiments/r4/extra.json", "{}\n")
    errors, warnings = prov.verify(repo, strict=False)
    assert not errors and any("extra.json" in w for w in warnings)
    assert "not indexed: experiments/r4/extra.json" in failures(repo)


def test_strict_needs_an_index(repo):
    (repo / prov.INDEX_PATH).unlink()
    assert "no experiments/r4/artifact_index.json" in failures(repo)


def test_a_tampered_split_fails_even_after_the_index_is_rewritten(repo):
    splits = json.loads((repo / prov.SPLITS).read_text(encoding="utf-8"))
    first, second = (fold["test_ids"] for fold in splits["outer_folds"][:2])
    first[0], second[0] = second[0], first[0]
    put(repo, prov.SPLITS, json.dumps(splits))
    assert "does not match its digests" in failures(repo)
    with pytest.raises(prov.ProvenanceError, match="outer fold"):
        prov.write_index(repo, accept_changes=True)


def test_a_changed_protocol_no_longer_matches_the_splits(repo):
    protocol = json.loads((repo / prov.PROTOCOL).read_text(encoding="utf-8"))
    protocol["high_risk_threshold"] = -5.0
    put(repo, prov.PROTOCOL, json.dumps(protocol))
    assert "not built from this protocol" in failures(repo)


def test_the_index_does_not_absorb_a_change_without_being_told(repo):
    recorded = (repo / prov.INDEX_PATH).read_bytes()
    arrays(repo, PREDICTIONS, **predictions(final_risk=np.zeros(40)))
    with pytest.raises(prov.ProvenanceError, match="accept-changes"):
        prov.write_index(repo)
    assert (repo / prov.INDEX_PATH).read_bytes() == recorded
    assert prov.write_index(repo, accept_changes=True)["modified"]
    assert prov.verify(repo, strict=True) == ([], [])


def test_gzipped_tables_are_hashed_by_content(tmp_path):
    text = b"event_id,raw_forecast\n1,-7.0\n"
    first = put(tmp_path, "a.csv.gz", gzip.compress(text, 1, mtime=0))
    second = put(tmp_path, "b.csv.gz", gzip.compress(text, 9, mtime=5))
    assert first.read_bytes() != second.read_bytes()
    assert prov.file_record(first) == prov.file_record(second)
    other = put(tmp_path, "c.csv.gz", gzip.compress(text.replace(b"-7", b"-5"), mtime=0))
    assert prov.file_record(first) != prov.file_record(other)


def test_exact_tolerance_and_decision_are_separate_verdicts():
    base = np.array([-7.0, -6.0 + 1e-12, -5.0])
    same = prov.compare_array("challenge_forecast", base, base.copy())
    assert same["exact"] and same["within_tolerance"] and same["decision_equal"]

    nearly = prov.compare_array("challenge_forecast", base, base + [1e-13, 0, 0])
    assert not nearly["exact"] and nearly["within_tolerance"] and nearly["decision_equal"]

    # Inside the tolerance, but one forecast crosses -6: the call changed.
    crossed = prov.compare_array("challenge_forecast", base, base - [0, 2e-12, 0])
    assert crossed["within_tolerance"] and not crossed["decision_equal"]
    assert crossed["changed_calls"] == 1

    far = prov.compare_array("challenge_forecast", base, base + [0.5, 0, 0])
    assert not far["within_tolerance"] and far["decision_equal"]


def test_discrete_arrays_compare_exactly():
    result = prov.compare_array("selected", np.array([1, 2]), np.array([1, 3]))
    assert not result["within_tolerance"] and not result["decision_equal"]


def test_a_changed_review_selection_is_reported():
    score = np.linspace(0, 1, 40)  # 5% of 20 is one review per block
    swapped = score.copy()
    swapped[[18, 19]] = swapped[[19, 18]] + [1e-12, -1e-12]
    fold = np.repeat([0, 1], 20)
    result = prov.compare_array("ranking_score", score, swapped, atol=0.1, fold=fold)
    assert result["within_tolerance"] and result["changed_reviews"] == 2
    assert not result["decision_equal"]


def test_review_weights_share_ties_within_each_block():
    weights = prov.review_weights(np.array([1.0, 1.0, 0.0, 0.0]), np.array([0, 0, 1, 1]))
    assert weights.tolist() == [0.5, 0.5, 0.5, 0.5]


def test_compare_trees_reports_each_level(repo, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(repo, other)
    assert prov.compare_trees(repo, other)["exact"]
    forecast = predictions()["challenge_forecast"]
    forecast[1] = -5.0
    arrays(other, PREDICTIONS, **predictions(challenge_forecast=forecast))
    put(other, "experiments/r4/demo.json", '{"selected_config_id": "a", "loss": 0.50000000001}\n')
    result = prov.compare_trees(repo, other)
    assert not result["exact"] and not result["decision_equal"]
    assert result["changed_calls"] == 1
    report = result["files"]["experiments/r4/demo.json"]
    assert report["within_tolerance"] and report["decision_equal"] and not report["exact"]


def test_run_metadata_and_figures_are_not_decisions(repo, tmp_path):
    put(repo, "ml/artifacts/r4/demo/runtime.json", '{"total_seconds": 1}\n')
    put(repo, "ml/artifacts/r4/demo/curve.png", b"one")
    put(repo, "experiments/r4/demo_env.json", '{"python": "3.14.0"}\n')
    other = tmp_path / "other"
    shutil.copytree(repo, other)
    put(other, "ml/artifacts/r4/demo/runtime.json", '{"total_seconds": 2}\n')
    put(other, "ml/artifacts/r4/demo/curve.png", b"two")
    put(other, "experiments/r4/demo_env.json", '{"python": "3.14.1"}\n')
    result = prov.compare_trees(repo, other)
    assert list(result["files"]) == ["experiments/r4/demo_env.json"]
    assert result["decision_equal"] and not result["exact"]


def test_a_long_table_is_reviewed_per_procedure_and_fold(tmp_path):
    header = "event_id,outer_fold,procedure,ranking_score\n"
    rows = [f"{i},0,{name},{i}" for name in ("a", "b") for i in range(20)]
    left = put(tmp_path, "l.csv", header + "\n".join(rows) + "\n")
    rows[0] = "0,0,a,100"  # moves the single review of procedure a from event 19 to event 0
    right = put(tmp_path, "r.csv", header + "\n".join(rows) + "\n")
    assert prov.compare_file(left, right)["changed_reviews"] == 2


def test_rng_streams_are_explicit_and_repeatable():
    first = prov.rng_stream(42, "bootstrap", 0).random(4)
    assert np.array_equal(first, prov.rng_stream(42, "bootstrap", 0).random(4))
    assert not np.array_equal(first, prov.rng_stream(42, "bootstrap", 1).random(4))
    with pytest.raises(ValueError):
        prov.rng_stream(42)


def script(body: str) -> str:
    return "import argparse\np = argparse.ArgumentParser()\n" + body


def test_discovery_reads_scripts_without_running_them(tmp_path):
    put(
        tmp_path,
        "scripts/r4_alpha.py",
        script('for name in ("local", "check"):\n    p.add_argument(f"--{name}")\n')
        + "raise SystemExit('imported')\n",
    )
    put(
        tmp_path,
        "scripts/r4_beta.py",
        script('p.add_argument("--check")\n')
        + "R4_PACKAGE = {'local_args': None, 'after': ['gamma']}\n",
    )
    put(tmp_path, "scripts/r4_gamma.py", script('p.add_argument("--smoke")\n') + "import r4_util\n")
    put(tmp_path, "scripts/r4_delta.py", "R4_PACKAGE = {'checks': 1}\n")
    put(tmp_path, "scripts/r4_verify.py", "")
    put(tmp_path, "ml/src/r4_util.py", "")
    put(tmp_path, "ml/src/r4_orphan.py", "")
    found = {p.name: p for p in prov.discover(tmp_path)}
    assert list(found) == ["alpha", "delta", "gamma", "beta", "orphan"]
    assert found["alpha"].check_args == ("--check",) and not found["alpha"].problems
    assert found["beta"].local_declared_none and not found["beta"].problems
    assert found["gamma"].smoke_args == ("--smoke",) and len(found["gamma"].problems) == 2
    assert "unknown R4_PACKAGE keys" in found["delta"].problems[0]
    assert found["orphan"].script is None
    assert prov.pending_packages(list(found.values()))[0] == "cascade"


def test_a_dependency_cycle_is_an_error(tmp_path):
    for name, other in (("a", "b"), ("b", "a")):
        put(tmp_path, f"scripts/r4_{name}.py", f"R4_PACKAGE = {{'after': ['{other}']}}\n")
    with pytest.raises(prov.ProvenanceError, match="cycle"):
        prov.discover(tmp_path)


def guarded(tmp_path: Path, body: str, **options) -> dict:
    put(tmp_path, "data/raw/test_data.csv", "a\n1\n")
    return prov.run_guarded(put(tmp_path, "probe.py", body), (), root=tmp_path, **options)


def test_the_guard_blocks_raw_data_unless_allowed(tmp_path):
    body = "open('data/raw/test_data.csv').read()\nprint('read')\n"
    blocked = guarded(tmp_path, body)
    assert blocked["returncode"] != 0 and blocked["violations"] == ["raw: test_data.csv"]
    allowed = guarded(tmp_path, body, allow_raw=True)
    assert allowed["returncode"] == 0 and not allowed["violations"]
    assert allowed["peak_memory_mb"] > 0


def test_the_guard_blocks_the_network_even_if_the_error_is_swallowed(tmp_path):
    body = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('example.invalid', 80), timeout=1)\n"
        "except Exception:\n"
        "    pass\n"
    )
    result = guarded(tmp_path, body, allow_raw=True)
    assert result["returncode"] == 3
    assert result["violations"][0].startswith("network")


def test_the_guard_follows_worker_processes(tmp_path):
    body = (
        "from concurrent.futures import ProcessPoolExecutor\n"
        "def peek(_):\n"
        "    return open('data/raw/test_data.csv').read()\n"
        "if __name__ == '__main__':\n"
        "    with ProcessPoolExecutor(2) as pool:\n"
        "        print(list(pool.map(peek, [0])))\n"
    )
    result = guarded(tmp_path, body)
    assert result["returncode"] != 0
    assert result["violations"] == ["raw: test_data.csv"]


def test_a_timeout_is_a_failure(tmp_path):
    result = guarded(tmp_path, "import time\ntime.sleep(30)\n", timeout=1)
    assert result["returncode"] == "timeout"


def test_environment_record_holds_no_paths_and_keeps_other_sections(tmp_path):
    put(tmp_path, "experiments/release-requirements.txt", "# c\nnumpy==0.0.1\n")
    record = prov.environment_record(tmp_path)
    assert record["differs_from_pins"]["numpy"]["pinned"] == "0.0.1"
    assert str(tmp_path) not in json.dumps(record)
    path = tmp_path / "environment.json"
    prov.update_environment(path, "smoke", record)
    prov.update_environment(path, "local", {"mode": "local"})
    assert set(json.loads(path.read_text(encoding="utf-8"))["sections"]) == {"local", "smoke"}


def test_replay_difference_accepts_only_float_noise():
    saved = b'{"a": [1, 2.5], "b": "x", "p": 0.1}\r\n'
    assert prov.replay_difference(saved, saved.replace(b"\r\n", b"\n")) == (True, "byte-identical")

    agrees, how = prov.replay_difference(
        saved, b'{"a": [1, 2.5000000000000004], "b": "x", "p": 0.1}'
    )
    assert agrees and "not byte-identical: 1 of" in how

    for rebuilt in (
        b'{"a": [1, 2.501], "b": "x", "p": 0.1}',
        b'{"a": [2, 2.5], "b": "x", "p": 0.1}',
        b'{"a": [1.0, 2.5], "b": "x", "p": 0.1}',
        b'{"a": [1, 2.5], "b": "y", "p": 0.1}',
        b'{"a": [1, 2.5], "b": "x"}',
        b'{"a": [1, 2.5, 3], "b": "x", "p": 0.1}',
    ):
        assert not prov.replay_difference(saved, rebuilt)[0], rebuilt
