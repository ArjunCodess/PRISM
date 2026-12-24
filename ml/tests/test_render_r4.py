import copy
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import render_r4 as r4  # noqa: E402

REPORTS = r4.load_reports()
DATA = r4.figure_data(REPORTS, r4.load_development())
DOCUMENTS = ("main.tex", "supplement.tex", "workshop4.tex", "conference.tex")
# Versions that state the release hash count or compare with published scores.
VERSIONS = ("main.tex", "workshop4.tex", "conference.tex")
# Nothing that names the author or the repository may reach an anonymous version.
IDENTIFYING = re.compile(
    r"arjun|prakash|montessori|lucknow|kanpur|india\b|github|prism|fmts|docs/|scripts/"
    r"|experiments/|users\b|commit [0-9a-f]{7}",
    re.I,
)


def definitions(text):
    return re.findall(r"\\newcommand\{\\(Four[A-Za-z]+)\}", text)


def tracked_copy(folder):
    tex, figures, doc = folder / "r4.tex", folder / "figures", folder / "results.md"
    shutil.copy(r4.TEX, tex)
    shutil.copy(r4.DOC, doc)
    shutil.copytree(r4.FIGURES, figures)
    return tex, figures, doc


def test_tracked_outputs_match_the_reports():
    assert r4.check(r4.TEX, r4.FIGURES, r4.DOC, REPORTS, DATA) == []


def test_a_fresh_render_reproduces_the_tracked_text(tmp_path):
    tex, figures, doc = tmp_path / "r4.tex", tmp_path / "figures", tmp_path / "results.md"
    arguments = ["--tex", str(tex), "--figures", str(figures), "--doc", str(doc)]
    assert r4.main(arguments) == 0
    assert r4.main(["--check", *arguments]) == 0
    for fresh, tracked in (
        (tex, r4.TEX),
        (doc, r4.DOC),
        (figures / r4.DATA_NAME, r4.FIGURES / r4.DATA_NAME),
    ):
        assert r4.lf(fresh.read_text(encoding="utf-8")) == r4.lf(
            tracked.read_text(encoding="utf-8")
        )


def test_check_ignores_line_endings(tmp_path):
    tex, figures, doc = tracked_copy(tmp_path)
    for path in (tex, doc, figures / r4.DATA_NAME):
        path.write_bytes(r4.lf(path.read_text(encoding="utf-8")).replace("\n", "\r\n").encode())
    assert r4.check(tex, figures, doc, REPORTS, DATA) == []


def test_check_finds_edited_and_missing_outputs(tmp_path):
    tex, figures, doc = tracked_copy(tmp_path)
    original = tex.read_text(encoding="utf-8")
    edited = original.replace(r"{\FourHOneChallenger}{0.839}", r"{\FourHOneChallenger}{0.739}")
    assert edited != original
    tex.write_text(edited, encoding="utf-8")
    (figures / "landmarks.png").unlink()
    problems = r4.check(tex, figures, doc, REPORTS, DATA)
    assert [line.split(":")[0] for line in problems] == ["stale", "missing"]
    assert problems[0].endswith("r4.tex") and problems[1].endswith("landmarks.png")


def test_a_figure_drawn_from_other_values_is_stale(tmp_path):
    tex, figures, doc = tracked_copy(tmp_path)
    changed = copy.deepcopy(DATA)
    changed["landmarks"]["positives"] += 1
    problems = r4.check(tex, figures, doc, REPORTS, changed)
    assert any(line.startswith("stale") and line.endswith("landmarks.png") for line in problems)
    assert not any(line.endswith("detection_curves.png") for line in problems)


def test_macros_are_defined_once_and_every_use_resolves():
    names = definitions(r4.TEX.read_text(encoding="utf-8"))
    assert len(names) == len(set(names))
    used = set()
    for document in DOCUMENTS:
        text = (ROOT / "paper" / document).read_text(encoding="utf-8")
        assert r"\input{r4_results}" in text
        used |= set(re.findall(r"\\(Four[A-Za-z]+)", text))
    assert used and used <= set(names), sorted(used - set(names))


def test_primary_results_are_the_reported_ones_and_none_is_favourable():
    primary = REPORTS["inference"]["primary"]
    tex = r4.TEX.read_text(encoding="utf-8")
    for prefix, key in (("HOne", "H1"), ("HTwo", "H2")):
        levels = primary[key]["levels"]
        assert rf"{{\Four{prefix}Challenger}}{{{levels['challenger']:.3f}}}" in tex
        assert rf"{{\Four{prefix}Comparator}}{{{levels['comparator']:.3f}}}" in tex
    # The rendered record states "not supported": lower loss and more events would favour.
    assert primary["H1"]["estimate"] > 0 and primary["H2"]["estimate"] > 0
    assert primary["H3"]["estimate"] < 0
    assert all(primary[key]["p_holm"] > 0.05 for key in ("H1", "H2", "H3"))


def test_facts_reject_names_that_latex_cannot_define():
    facts = r4.Facts()
    facts.add("Alpha", "1", "source", "note")
    with pytest.raises(ValueError):
        facts.add("Alpha", "2", "source", "note")
    with pytest.raises(ValueError):
        facts.add("Alpha2", "2", "source", "note")


def paper(name):
    return (ROOT / "paper" / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["workshop4.tex", "conference.tex", "tmlr.tex"])
def test_anonymous_sources_name_nobody(name):
    assert IDENTIFYING.findall(paper(name)) == []


def test_tmlr_build_only_switches_the_main_source_to_anonymous():
    lines = [line for line in paper("tmlr.tex").splitlines() if not line.startswith("%")]
    assert lines == [r"\def\AnonBuild{}", r"\input{main}"]


def test_main_keeps_identifying_text_out_of_the_anonymous_branch():
    # Resolve the source's \ifanon switches as the anonymous build does.
    text = re.sub(r"(?<!\\)%[^\n]*", "", paper("main.tex").replace("\r\n", "\n"))
    text = text.replace(r"\newif\ifanon", "").replace(r"\ifdefined\AnonBuild\anontrue\fi", "")
    kept, stack = [], []
    for token in re.split(r"(\\ifanon\b|\\else\b|\\fi\b)", text):
        if token == r"\ifanon":
            stack.append(True)
        elif token == r"\else" and stack:
            stack[-1] = not stack[-1]
        elif token == r"\fi" and stack:
            stack.pop()
        elif all(stack):
            kept.append(token)
    assert not stack
    # File names of generated inputs are not printed.
    printed = re.sub(r"\\input\{[^}]*\}", "", "".join(kept))
    assert IDENTIFYING.findall(printed) == []


def test_side_by_side_scores_share_metric_and_events_with_the_published_baseline():
    # Uriot et al. 2022: training events 0.330/0.411/0.804 on 8,293; test 0.513/0.739/0.694.
    summaries = REPORTS["history"]["summaries"]
    for split, published, events in (
        ("development", (0.330, 0.411, 0.804), (8293, 66)),
        ("official", (0.513, 0.739, 0.694), (2167, 150)),
    ):
        ours = summaries[split]["persistence"]
        assert tuple(round(ours[key], 3) for key in ("mse_hr", "f2", "esa_loss")) == published
        assert (ours["n"], ours["positives"]) == events
    for name in VERSIONS:
        assert r"\FourDevPersistLoss{} & \FourOffPersistLoss{}\\" in paper(name)


def test_stated_release_hash_count_is_the_current_one():
    def load(rel):
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))

    build = load("paper/build_manifest.json")
    count = (
        len(load("experiments/release_manifest.json")["files"])
        + len(load("ml/artifacts/fmts_review/artifact_hashes.json"))
        + 3  # table_manifest.json records a report, a table and a figure
        + len(build["artifacts"])
        + len(build["figures"])
    )
    for name in VERSIONS:
        assert rf"\newcommand{{\ReleaseHashes}}{{{count}}}" in paper(name), (name, count)
