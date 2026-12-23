import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "scenario",
    [
        "match",
        "verify_failure",
        "mismatch",
        "analysis_failure",
        "selector_mismatch",
        "alert_failure",
        "ensemble_mismatch",
        "r4_index_failure",
        "r4_replay_failure",
    ],
)
def test_replay_cli(tmp_path, scenario):
    for directory in ("scripts", "ml/src", "experiments"):
        (tmp_path / directory).mkdir(parents=True)

    script = tmp_path / "scripts/reproduce.py"
    shutil.copyfile(ROOT / "scripts/reproduce.py", script)
    (tmp_path / "scripts/verify_release.py").write_text(
        f"import sys\nassert sys.argv[1:] == ['--strict']\n"
        f"print('verified first', flush=True)\nraise SystemExit({scenario == 'verify_failure'})\n",
        encoding="utf-8",
    )
    shipped = {}
    for name in ("atom_shift", "review_budget", "selector"):
        report = tmp_path / f"experiments/{name}.json"
        shipped[report] = b'{"value": 1.0, "other": null}\r\n'
        report.write_bytes(shipped[report])
        value = 1.0
        if name == "atom_shift":
            value += 1e-13
            if scenario == "mismatch":
                value = 2.0
        if name == "selector" and scenario == "selector_mismatch":
            value += 1e-10
        status = 2 if name == "atom_shift" and scenario == "analysis_failure" else 0
        payload = json.dumps({"other": None, "value": value})
        options = (
            ["--config", "experiments/selector_config.json", "--stage", "report"]
            if name == "selector"
            else []
        )
        (tmp_path / f"ml/src/{name}.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            f"assert sys.argv[1:-2] == {options!r}\n"
            "flag, output = sys.argv[-2:]\nassert flag == '--output'\n"
            "assert Path(output).resolve().parent != Path('experiments').resolve()\n"
            f"Path(output).write_text({payload!r}, encoding='utf-8')\n"
            f"raise SystemExit({status})\n",
            encoding="utf-8",
        )

    ensemble_report = tmp_path / "experiments/ensemble_audit.json"
    shipped[ensemble_report] = b'{"ensemble": 1}\n'
    ensemble_report.write_bytes(shipped[ensemble_report])
    replayed = b'{"ensemble": 2}\n' if scenario == "ensemble_mismatch" else b'{"ensemble": 1}\n'
    (tmp_path / "scripts/alert_audit.py").write_text(
        f"import sys\nassert sys.argv[1:] == ['--check']\n"
        f"raise SystemExit({3 if scenario == 'alert_failure' else 0})\n",
        encoding="utf-8",
    )
    (tmp_path / "scripts/ensemble_audit.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert sys.argv[1:-1] == ['replay', '--report']\n"
        "assert Path(sys.argv[-1]).resolve().parent != Path('experiments').resolve()\n"
        f"Path(sys.argv[-1]).write_bytes({replayed!r})\n",
        encoding="utf-8",
    )

    for name, option, failing in (
        ("r4_verify", "--strict", "r4_index_failure"),
        ("r4_reproduce", "--check", "r4_replay_failure"),
    ):
        (tmp_path / f"scripts/{name}.py").write_text(
            f"import sys\nassert sys.argv[1:] == [{option!r}]\n"
            f"raise SystemExit({4 if scenario == failing else 0})\n",
            encoding="utf-8",
        )

    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path / "scripts", capture_output=True, text=True
    )

    assert result.returncode == (0 if scenario == "match" else 1)
    assert ("replay matched: experiments/ensemble_audit.json" in result.stdout) == (
        scenario not in ("verify_failure", "ensemble_mismatch")
    )
    assert ("replay matched: experiments/alert_audit.json" in result.stdout) == (
        scenario not in ("verify_failure", "alert_failure")
    )
    if scenario == "alert_failure":
        assert "alert audit check exited with status 3" in result.stderr
    if scenario == "ensemble_mismatch":
        assert "experiments/ensemble_audit.json differs from its replay" in result.stderr
    assert result.stdout.splitlines()[0] == "verified first"
    for name, option, failing in (
        ("r4_verify", "--strict", "r4_index_failure"),
        ("r4_reproduce", "--check", "r4_replay_failure"),
    ):
        ran = scenario not in ("verify_failure", failing)
        assert (f"round 4 passed: scripts/{name}.py {option}" in result.stdout) == ran
        if scenario == failing:
            assert f"scripts/{name}.py {option} exited with 4" in result.stderr
    assert ("replay matched: experiments/review_budget.json" in result.stdout) == (
        scenario != "verify_failure"
    )
    assert ("replay matched: experiments/atom_shift.json" in result.stdout) == (
        scenario not in ("verify_failure", "mismatch", "analysis_failure")
    )
    assert ("replay matched: experiments/selector.json" in result.stdout) == (
        scenario not in ("verify_failure", "selector_mismatch")
    )
    if scenario == "mismatch":
        assert "experiments/atom_shift.json differs at $.value" in result.stderr
    if scenario == "analysis_failure":
        assert "atom_shift exited with status 2" in result.stderr
    if scenario == "selector_mismatch":
        assert "experiments/selector.json differs at $.value" in result.stderr
    assert all(report.read_bytes() == content for report, content in shipped.items())
