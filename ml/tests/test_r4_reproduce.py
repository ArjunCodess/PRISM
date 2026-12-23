import importlib.util
import json
import sys
from pathlib import Path

import pytest
import r4_provenance as prov

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = (prov.PROTOCOL, prov.SPLITS, *prov.PINNED_INPUTS)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


reproduce, refit, verify = (load(f"r4_{n}") for n in ("reproduce", "refit", "verify"))

# A package that follows the convention: --local writes its arrays from the raw file, --check
# replays the report from the arrays alone.
PACKAGE = """
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARRAYS = ROOT / "ml/artifacts/r4/demo/predictions.npz"
REPORT = ROOT / "experiments/r4/demo.json"


def report():
    with np.load(ARRAYS) as data:
        forecast = data["challenge_forecast"]
    return (json.dumps({"high_calls": int((forecast >= -6).sum())}) + "\\n").encode()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--local", "--check", "--smoke"):
        mode.add_argument(flag, action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print("demo smoke")
        return 0
    if args.local:
        rows = (ROOT / "data/raw/test_data.csv").read_text().split()
        ARRAYS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ARRAYS, challenge_forecast=np.array(rows, dtype=float))
        REPORT.write_bytes(report())
        return 0
    if REPORT.read_bytes() != report():
        print("report differs from a replay")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


def put(root: Path, rel: str, content) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
    return path


@pytest.fixture
def repo(tmp_path) -> Path:
    """A small repository with the real contract files, invented raw files and one package."""
    root = tmp_path / "repo"
    for rel in CONTRACT:
        put(root, rel, (ROOT / rel).read_bytes())
    raw = {"train_data.zip": b"train", "test_data.csv": b"-7.0\n-5.0\n"}
    raw["zenodo_4463683.zip"] = b"zenodo"
    for name, content in raw.items():
        put(root, f"data/raw/{name}", content)
    hashes = {name: prov.sha256(content) for name, content in raw.items()}
    put(root, prov.RAW_PROVENANCE, json.dumps(hashes))
    splits = json.loads((root / prov.SPLITS).read_text(encoding="utf-8"))
    put(root, prov.SPLITS, json.dumps(splits | {"raw_sha256": hashes}))
    put(root, "experiments/release_manifest.json", '{"files": {"experiments/old.json": {}}}')
    put(root, "experiments/old.json", "{}\n")
    put(root, "scripts/r4_demo.py", PACKAGE)
    put(root, "scripts/r4_prepare.py", "print('prepare ok')\n")
    assert (
        prov.run_guarded(root / "scripts/r4_demo.py", ("--local",), root, True)["returncode"] == 0
    )
    prov.write_index(root)
    return root


def check(root: Path, capsys, *extra: str) -> tuple[int, str]:
    status = reproduce.main(["--check", "--root", str(root), *extra])
    captured = capsys.readouterr()
    return status, captured.out + captured.err


def test_replay_passes_without_raw_data_and_lists_pending_packages(repo, capsys):
    for path in (repo / "data/raw").iterdir():
        path.unlink()
    status, output = check(repo, capsys)
    assert status == 0, output
    assert "packages replayed: demo" in output
    for name in ("cascade", "history", "utility", "inference"):
        assert f"pending: {name}" in output


def test_replay_and_strict_verify_fail_on_a_tampered_report(repo, capsys):
    put(repo, "experiments/r4/demo.json", '{"high_calls": 2}\n')
    status, output = check(repo, capsys)
    assert status == 1
    assert "demo: --check exit 1" in output and "modified: experiments/r4/demo.json" in output
    assert verify.main(["--strict", "--root", str(repo)]) == 1


def test_strict_verify_passes_and_write_index_refuses_a_change(repo, capsys):
    assert verify.main(["--strict", "--root", str(repo)]) == 0
    put(repo, "experiments/r4/demo.json", "{}\n")
    assert verify.main(["--write-index", "--root", str(repo)]) == 1
    assert "accept-changes" in capsys.readouterr().err


def test_a_check_that_reads_raw_data_fails_offline(repo, capsys):
    text = PACKAGE.replace(
        "    if REPORT.read_bytes()",
        "    open(ROOT / 'data/raw/test_data.csv')\n    if REPORT.read_bytes()",
    )
    put(repo, "scripts/r4_demo.py", text)
    status, output = check(repo, capsys)
    assert status == 1 and "reads data/raw, so it cannot replay offline" in output
    assert check(repo, capsys, "--allow-raw")[0] == 0
    put(repo, "scripts/r4_demo.py", text + "\nR4_PACKAGE = {'check_needs_raw': True}\n")
    status, output = check(repo, capsys)
    assert status == 0 and "NOT REPLAYED demo" in output


def test_a_check_that_writes_is_a_failure(repo, capsys):
    put(
        repo,
        "scripts/r4_demo.py",
        PACKAGE.replace(
            "    if REPORT.read_bytes()",
            "    (ROOT / 'experiments/old.json').write_text('[]')\n"
            "    (ROOT / 'experiments/r4/demo_extra.json').write_text('[]')\n"
            "    if REPORT.read_bytes()",
        ),
    )
    status, output = check(repo, capsys)
    assert status == 1
    assert "released evidence changed during replay: experiments/old.json" in output
    assert "--check changed an artifact (unindexed): experiments/r4/demo_extra.json" in output


def test_a_script_without_check_fails_and_required_packages_must_exist(repo, capsys):
    put(repo, "scripts/r4_utility.py", "print('no options')\n")
    status, output = check(repo, capsys, "--require", "cascade")
    assert status == 1
    assert "utility: no --check" in output
    assert "cascade: required but not available" in output


def test_smoke_runs_the_contract_and_declared_packages(repo, capsys):
    assert refit.main(["--smoke", "--root", str(repo)]) == 0
    output = capsys.readouterr().out
    assert "contract fixture: " in output and "demo smoke" in output
    record = json.loads((repo / prov.ENVIRONMENT_PATH).read_text(encoding="utf-8"))
    smoke = record["sections"]["smoke"]
    assert smoke["passed"] and smoke["wall_seconds"] > 0 and smoke["peak_memory_mb"] > 0
    assert [step["name"] for step in smoke["steps"]] == ["contract fixture", "demo smoke"]
    assert prov.verify(repo, strict=True) == ([], [])


def test_full_refit_reproduces_and_exports(repo, tmp_path, capsys):
    output = tmp_path / "out"
    assert refit.main(["--local", "--root", str(repo), "--output-dir", str(output)]) == 0
    assert "exact=True" in capsys.readouterr().out
    assert (output / "artifacts/ml/artifacts/r4/demo/predictions.npz").is_file()
    assert json.loads((output / "comparison.json").read_text(encoding="utf-8"))["exact"]
    assert (output / "environment.json").is_file()
    left = str(output / "artifacts")
    assert verify.main(["--compare", left, str(repo), "--root", str(repo)]) == 0


def test_full_refit_reports_a_changed_call(repo, tmp_path, capsys):
    changed = b"-5.0\n-5.0\n"
    put(repo, "data/raw/test_data.csv", changed)
    hashes = json.loads((repo / prov.RAW_PROVENANCE).read_text(encoding="utf-8"))
    hashes["test_data.csv"] = prov.sha256(changed)
    put(repo, prov.RAW_PROVENANCE, json.dumps(hashes))
    splits = json.loads((repo / prov.SPLITS).read_text(encoding="utf-8"))
    put(repo, prov.SPLITS, json.dumps(splits | {"raw_sha256": hashes}))
    assert refit.main(["--local", "--root", str(repo)]) == 0
    assert "decision_equal=False changed_calls=1" in capsys.readouterr().out


def test_full_refit_refuses_a_wrong_raw_input(repo, capsys):
    put(repo, "data/raw/train_data.zip", b"tampered")
    assert refit.main(["--local", "--root", str(repo)]) == 1
    assert "SHA-256 mismatch for data/raw/train_data.zip" in capsys.readouterr().err


def test_zenodo_zip_must_match_and_never_replaces_a_file(repo, tmp_path):
    other = put(tmp_path, "other.zip", b"not the record")
    recorded = refit.recorded_raw_hashes(repo)
    with pytest.raises(prov.ProvenanceError, match="Zenodo"):
        refit.materialise_raw(other, repo / "data/raw", recorded)


def test_contract_fixture_is_deterministic():
    assert refit.contract_fixture() == refit.contract_fixture()


@pytest.mark.parametrize("name", ["r4-research.yml", "r4-refit.yml"])
def test_workflows_use_the_repository_action_versions(name):
    text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
    allowed = {"checkout": "v7", "setup-python": "v7", "cache": "v6", "upload-artifact": "v7"}
    used = [
        line.split("uses: actions/")[1].split("@") for line in text.splitlines() if "uses:" in line
    ]
    assert used and all(allowed[action] == version.strip() for action, version in used)


def test_the_committed_tree_is_consistent():
    """Contract files of this repository agree with each other, offline."""
    assert prov.split_errors(ROOT) == []
