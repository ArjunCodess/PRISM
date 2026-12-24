"""The build manifest must describe a clean, current build of every paper document."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_release as vr
import write_build_manifest as wb

LOG = (
    "This is pdfTeX, Version 3.14-2.6-1.40.28 (MiKTeX 25.12) (preloaded format=pdflatex)\n"
    "{extra}\nOutput written on {name}.pdf (1\n2 pages, 345 bytes).\n"
)


@pytest.fixture
def repo(tmp_path):
    files = {
        "paper/main.tex": "\\input{audit_results}\\includegraphics[a]{../docs/figures/f.png}",
        "paper/supplement.tex": "\\input{audit_results.tex}",
        "paper/workshop4.tex": "\\input{audit_results}\\bibliography{references}",
        "paper/conference.tex": "\\usepackage{venue}\\bibliographystyle{plain}",
        "paper/tmlr.tex": "\\def\\AnonBuild{}\\input{main}",
        "paper/venue.sty": "% style",
        "paper/references.bib": "@misc{x}",
        "paper/audit_results.tex": "%",
        "paper/fmts_review_numbers.tex": "%",
        "paper/fmts_review_table.tex": "%",
        "docs/figures/f.png": "png",
    }
    for name in wb.DOCUMENTS:
        files[f"paper/{name}.pdf"] = f"%PDF {name}"
        files[f"paper/{name}.log"] = LOG.format(name=name, extra="Underfull \\hbox")
    for i, (rel, text) in enumerate(files.items()):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        os.utime(path, (1000 + i, 1000 + i))
    return tmp_path


def test_clean_build_is_recorded(repo):
    assert wb.main(["--root", str(repo)]) == 0
    manifest = json.loads((repo / "paper/build_manifest.json").read_text())
    assert manifest["compiler"] == "pdfTeX 3.14-2.6-1.40.28 (MiKTeX 25.12)"
    assert manifest["artifacts"]["main.pdf"]["pages"] == 12
    assert "audit_results.tex" in manifest["artifacts"]
    assert set(manifest["figures"]) == {"docs/figures/f.png"}
    assert manifest["artifacts"]["workshop4.pdf"]["pages"] == 12
    assert "references.bib" in manifest["artifacts"]
    assert manifest["artifacts"]["conference.pdf"]["pages"] == 12
    assert manifest["artifacts"]["tmlr.pdf"]["pages"] == 12
    # Local style files are inputs; those of the TeX distribution are not.
    assert "venue.sty" in manifest["artifacts"]
    assert "plain.bst" not in manifest["artifacts"]


@pytest.mark.parametrize(
    "line",
    [
        "Overfull \\hbox (0.55pt too wide) in paragraph at lines 1--2",
        "LaTeX Warning: Reference `tab:x' on page 1 undefined on input line 3.",
        "LaTeX Warning: Citation `x' on page 1 undefined on input line 3.",
        "LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.",
    ],
)
def test_warnings_are_refused(repo, line, capsys):
    (repo / "paper/supplement.log").write_text(LOG.format(name="supplement", extra=line))
    assert wb.main(["--root", str(repo)]) == 1
    assert line in capsys.readouterr().err
    assert not (repo / "paper/build_manifest.json").exists()


@pytest.mark.parametrize(
    "rel",
    [
        "paper/main.tex",
        "paper/audit_results.tex",
        "paper/workshop4.tex",
        "paper/references.bib",
        "docs/figures/f.png",
    ],
)
def test_pdf_older_than_its_inputs_is_refused(repo, rel):
    os.utime(repo / rel, (5000, 5000))
    assert wb.main(["--root", str(repo)]) == 1
    assert not (repo / "paper/build_manifest.json").exists()


def test_tracked_manifest_records_every_paper_input():
    manifest = json.loads((ROOT / "paper/build_manifest.json").read_text())
    inputs, figures = vr.paper_inputs(ROOT)
    assert "paper/audit_results.tex" in inputs
    assert figures == set(manifest["figures"])
    assert {
        "docs/figures/fmts-remedy-decomposition.png",
        "docs/figures/review-sensitivity.png",
    } <= figures
    assert {rel.removeprefix("paper/") for rel in inputs} <= set(manifest["artifacts"])


def test_nested_tex_inputs_and_figures_are_recorded(repo):
    audit = repo / "paper/audit_results.tex"
    audit.write_text("% \\input{missing}\n\\input{nested}\\includegraphics{../docs/figures/r2.png}")
    nested = repo / "paper/nested.tex"
    nested.write_text("% generated")
    figure = repo / "docs/figures/r2.png"
    figure.write_bytes(b"png")
    for path in (audit, nested, figure):
        os.utime(path, (1000, 1000))
    manifest = wb.build_manifest(repo)
    assert "nested.tex" in manifest["artifacts"]
    assert "docs/figures/r2.png" in manifest["figures"]


def test_undistributed_style_is_never_recorded_or_needed(repo, capsys):
    source = repo / "paper/conference.tex"
    source.write_text("\\usepackage{IAAConference}", encoding="utf-8")
    style = repo / "paper/IAAConference.sty"
    style.write_text("% third party", encoding="utf-8")
    for path in (source, style):
        os.utime(path, (1000, 1000))
    assert wb.main(["--root", str(repo)]) == 0
    first = json.loads((repo / "paper/build_manifest.json").read_text())
    assert "IAAConference.sty" not in first["artifacts"]

    # Without the style, conference.pdf is not rebuilt and its entry is kept.
    style.unlink()
    (repo / "paper/conference.log").unlink()
    assert wb.main(["--root", str(repo)]) == 0
    assert json.loads((repo / "paper/build_manifest.json").read_text()) == first

    # A changed source cannot be recorded without rebuilding.
    source.write_text("\\usepackage{IAAConference} changed", encoding="utf-8")
    assert wb.main(["--root", str(repo)]) == 1
    assert "paper/IAAConference.sty" in capsys.readouterr().err
