import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("scenario", ["match", "verify_failure", "mismatch", "analysis_failure"])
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
    for name in ("atom_shift", "review_budget"):
        report = tmp_path / f"experiments/{name}.json"
        shipped[report] = b'{"value": 1.0, "other": null}\r\n'
        report.write_bytes(shipped[report])
        value = 1.0
        if name == "atom_shift":
            value += 1e-13
            if scenario == "mismatch":
                value = 2.0
        status = 2 if name == "atom_shift" and scenario == "analysis_failure" else 0
        payload = json.dumps({"other": None, "value": value})
        (tmp_path / f"ml/src/{name}.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "flag, output = sys.argv[1:]\nassert flag == '--output'\n"
            "assert Path(output).resolve().parent != Path('experiments').resolve()\n"
            f"Path(output).write_text({payload!r}, encoding='utf-8')\n"
            f"raise SystemExit({status})\n",
            encoding="utf-8",
        )

    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path / "scripts", capture_output=True, text=True
    )

    assert result.returncode == (0 if scenario == "match" else 1)
    assert result.stdout.splitlines()[0] == "verified first"
    assert ("replay matched: experiments/review_budget.json" in result.stdout) == (
        scenario != "verify_failure"
    )
    assert ("replay matched: experiments/atom_shift.json" in result.stdout) == (scenario == "match")
    if scenario == "mismatch":
        assert "experiments/atom_shift.json differs at $.value" in result.stderr
    if scenario == "analysis_failure":
        assert "atom_shift exited with status 2" in result.stderr
    assert all(report.read_bytes() == content for report, content in shipped.items())
