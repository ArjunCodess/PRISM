from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_release as vr

OUT = vr.EVIDENCE_DIR
FIGURE = "docs/figures/fmts-remedy-decomposition.png"


def put(root: Path, rel: str, data: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def sha(root: Path, rel: str) -> str:
    return vr.digest((root / rel).read_bytes())


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A miniature repository with the same layout and internal manifests as the real one."""
    put(tmp_path, f"{OUT}/esa_seed42.json", b'{"a": 1}\r\n')
    put(tmp_path, f"{OUT}/runtime.json", b'{"python": "3.14"}\r\n')
    put(tmp_path, f"{OUT}/esa_seed42_test_predictions.npz", b"PK\x03\x04\r\n\x00\xff\r\nbinary")
    put(tmp_path, "experiments/fmts_review.json", b'{"seeds": [42]}\n')
    put(tmp_path, "experiments/requirements-fmts-review.txt", b"numpy==2.4.0\n")
    for rel in vr.ANALYSIS_REPORTS:
        put(tmp_path, rel, b'{"analysis": true}\r\n')
    put(tmp_path, "paper/fmts_review_table.tex", b"a & b\\\\\r\n")
    put(
        tmp_path,
        "paper/main.tex",
        b"\\input{audit_results}\r\n"
        b"\\includegraphics[width=1in]{../docs/figures/fmts-remedy-decomposition.png}\r\n",
    )
    put(tmp_path, "paper/audit_results.tex", b"% generated\r\n")
    put(tmp_path, "paper/main.pdf", b"%PDF-1.5\r\nbinary\r\n")
    put(tmp_path, "docs/figures/fmts-remedy-decomposition.png", b"\x89PNG\r\n\x1a\nbinary")
    table = {
        "source_sha256": sha(tmp_path, f"{OUT}/esa_seed42.json"),
        "table_sha256": sha(tmp_path, "paper/fmts_review_table.tex"),
        "figure_sha256": sha(tmp_path, "docs/figures/fmts-remedy-decomposition.png"),
    }
    put(tmp_path, f"{OUT}/table_manifest.json", json.dumps(table).encode())
    names = ("esa_seed42.json", "runtime.json", "table_manifest.json")
    hashes = {n: sha(tmp_path, f"{OUT}/{n}") for n in names}
    put(tmp_path, f"{OUT}/artifact_hashes.json", json.dumps(hashes).encode())
    build = {
        "exit_status": 0,
        "artifacts": {
            n: {"sha256": sha(tmp_path, f"paper/{n}")}
            for n in ("main.tex", "main.pdf", "audit_results.tex")
        },
        "figures": {FIGURE: {"sha256": sha(tmp_path, FIGURE)}},
        "layout_and_reference_warnings": {"main.log": []},
    }
    put(tmp_path, "paper/build_manifest.json", json.dumps(build).encode())
    vr.write_manifest(tmp_path)
    return tmp_path


def failures(root: Path) -> list[str]:
    return vr.verify(root)[0]


def test_clean_fixture_passes(repo: Path):
    errors, warnings, checked = vr.verify(repo)
    assert errors == [] and warnings == [] and checked > 10
    assert vr.main(["--root", str(repo), "--strict"]) == 0


def test_real_repository_passes():
    errors, warnings, checked = vr.verify(ROOT)
    assert errors == warnings == []
    assert checked > 0


def test_manifest_covers_every_prediction_array_and_report():
    files = json.loads((ROOT / vr.MANIFEST).read_text())["files"]
    for rel in vr.covered_files(ROOT):
        assert rel in files
    assert sum(rel.endswith("_predictions.npz") for rel in files) > 0


def test_manifest_is_reproducible_and_lf_only(repo: Path):
    before = (repo / vr.MANIFEST).read_bytes()
    vr.write_manifest(repo)
    assert (repo / vr.MANIFEST).read_bytes() == before
    assert b"\r" not in before


def test_line_endings_do_not_matter_for_text(repo: Path):
    for rel in (f"{OUT}/esa_seed42.json", "paper/main.tex", "paper/fmts_review_table.tex"):
        data = (repo / rel).read_bytes()
        (repo / rel).write_bytes(vr.lf(data))
        assert failures(repo) == []
        (repo / rel).write_bytes(vr.lf(data).replace(b"\n", b"\r\n"))
        assert failures(repo) == []


def test_binary_files_are_not_line_ending_normalised(repo: Path):
    for rel in (f"{OUT}/esa_seed42_test_predictions.npz", "paper/main.pdf"):
        path = repo / rel
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        assert any(rel in line for line in failures(repo))


@pytest.mark.parametrize(
    "rel",
    [
        f"{OUT}/esa_seed42_test_predictions.npz",
        f"{OUT}/runtime.json",
        "experiments/fmts_review.json",
        *vr.ANALYSIS_REPORTS,
        "paper/main.tex",
        "paper/main.pdf",
        "paper/fmts_review_table.tex",
        "docs/figures/fmts-remedy-decomposition.png",
        f"{OUT}/artifact_hashes.json",
        f"{OUT}/table_manifest.json",
        "paper/build_manifest.json",
    ],
)
def test_one_flipped_byte_fails(repo: Path, rel: str):
    path = repo / rel
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    assert failures(repo)


@pytest.mark.parametrize(
    "rel",
    [
        f"{OUT}/esa_seed42_test_predictions.npz",
        f"{OUT}/runtime.json",
        "experiments/requirements-fmts-review.txt",
        *vr.ANALYSIS_REPORTS,
        "paper/main.pdf",
        "paper/fmts_review_table.tex",
        "docs/figures/fmts-remedy-decomposition.png",
        f"{OUT}/artifact_hashes.json",
        f"{OUT}/table_manifest.json",
        "paper/build_manifest.json",
        vr.MANIFEST,
    ],
)
def test_missing_file_fails(repo: Path, rel: str):
    (repo / rel).unlink()
    errors = failures(repo)
    assert errors and any(rel.split("/")[-1] in line for line in errors)


def test_truncated_or_empty_prediction_array_fails(repo: Path):
    path = repo / f"{OUT}/esa_seed42_test_predictions.npz"
    path.write_bytes(path.read_bytes()[:-3])
    assert failures(repo)
    path.write_bytes(b"")
    assert failures(repo)


def test_swapped_manifest_hash_fails(repo: Path):
    path = repo / vr.MANIFEST
    manifest = json.loads(path.read_text())
    manifest["files"][f"{OUT}/runtime.json"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    assert any("runtime.json" in line for line in failures(repo))


@pytest.mark.parametrize(
    "bad", ["not json", "null", "[]", '{"schema": 1, "files": [1]}', '{"schema": 2}']
)
def test_malformed_release_manifest_fails(repo: Path, bad: str):
    (repo / vr.MANIFEST).write_text(bad)
    assert failures(repo)


def test_manifest_cannot_point_outside_repository(repo: Path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "x.json"
    outside.write_text("{}")
    path = repo / vr.MANIFEST
    manifest = json.loads(path.read_text())
    manifest["files"]["../outside/x.json"] = {"sha256": vr.canonical_digest(outside)}
    path.write_text(json.dumps(manifest))
    assert any("unsafe path" in line for line in failures(repo))


def test_new_uncovered_report_warns_and_strict_fails(repo: Path):
    put(repo, f"{OUT}/new_seed99_test_predictions.npz", b"new")
    errors, warnings, _ = vr.verify(repo)
    assert any("new_seed99" in line for line in warnings)
    assert not any("new_seed99" in line for line in errors)
    assert vr.main(["--root", str(repo), "--strict"]) == 1


@pytest.mark.parametrize("rel", vr.ANALYSIS_REPORTS)
def test_strict_requires_analysis_report_even_if_omitted_from_manifest(repo: Path, rel: str):
    path = repo / vr.MANIFEST
    manifest = json.loads(path.read_text())
    del manifest["files"][rel]
    path.write_text(json.dumps(manifest))
    assert vr.main(["--root", str(repo), "--strict"]) == 1
    (repo / rel).unlink()
    assert vr.main(["--root", str(repo), "--strict"]) == 1


def test_artifact_hash_manifest_must_list_every_report(repo: Path):
    put(repo, f"{OUT}/extra.json", b"{}\n")
    vr.write_manifest(repo)
    assert any("different set" in line for line in failures(repo))


def test_build_manifest_failure_flags_fail(repo: Path):
    path = repo / "paper/build_manifest.json"
    build = json.loads(path.read_text())
    build["exit_status"] = 1
    path.write_text(json.dumps(build))
    assert failures(repo)
    build["exit_status"] = 0
    build["layout_and_reference_warnings"] = {"main.log": ["Overfull"]}
    path.write_text(json.dumps(build))
    assert failures(repo)


@pytest.mark.parametrize(
    ("section", "name", "rel"),
    [
        ("artifacts", "audit_results.tex", "paper/audit_results.tex"),
        ("figures", FIGURE, FIGURE),
    ],
)
def test_build_manifest_must_record_every_paper_input(repo: Path, section, name, rel):
    path = repo / "paper/build_manifest.json"
    build = json.loads(path.read_text())
    del build[section][name]
    path.write_text(json.dumps(build))
    assert f"paper/build_manifest.json: does not record {rel}" in failures(repo)


def test_build_manifest_figure_paths_stay_inside_repository(repo: Path):
    path = repo / "paper/build_manifest.json"
    build = json.loads(path.read_text())
    build["figures"]["../x.png"] = {"sha256": "0" * 64}
    path.write_text(json.dumps(build))
    assert any("unsafe path" in line for line in failures(repo))


def test_cli_exit_codes(repo: Path, capsys):
    assert vr.main(["--root", str(repo)]) == 0
    (repo / "paper/main.pdf").write_bytes(b"corrupt")
    assert vr.main(["--root", str(repo)]) == 1
    assert "paper/main.pdf" in capsys.readouterr().err


def test_write_manifest_requires_prediction_arrays(tmp_path: Path):
    put(tmp_path, f"{OUT}/runtime.json", b"{}\n")
    with pytest.raises(vr.ReleaseError):
        vr.write_manifest(tmp_path)


def test_real_manifest_survives_crlf_checkout(tmp_path: Path):
    """Copy the real covered text files with CRLF endings: the digests must still match."""
    files = json.loads((ROOT / vr.MANIFEST).read_text())["files"]
    shutil.copy(ROOT / vr.MANIFEST, put(tmp_path, vr.MANIFEST, b""))
    for rel in files:
        data = (ROOT / rel).read_bytes()
        if vr.is_text(rel):
            data = vr.lf(data).replace(b"\n", b"\r\n")
        put(tmp_path, rel, data)
    errors: list[str] = []
    assert vr.check_release_manifest(tmp_path, errors, []) == len(files)
    assert errors == []
