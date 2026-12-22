"""Record hashes, page counts and compiler warnings after a successful paper build.

scripts/compile-paper.ps1 runs this once every PDF compiles. It refuses to write, and exits
nonzero, when a log contains layout or reference warnings, or when a PDF is older than a file
it was built from. The previous manifest then no longer matches, so verify_release.py fails too.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from verify_release import PAPER_SOURCES, ROOT, canonical_digest, paper_inputs

DOCUMENTS = tuple(Path(source).stem for source in PAPER_SOURCES)
# Generated snippets embedded in main.tex by scripts/summarize_fmts_revision.py.
SNIPPETS = ("paper/fmts_review_numbers.tex", "paper/fmts_review_table.tex")
WARNING = re.compile(
    r"^(?:Overfull \\[hv]box|(?:LaTeX|Package \w+) Warning: "
    r"(?:Reference|Citation|There were (?:undefined|multiply)|Label\(s\) may have changed)"
    r"|! ).*",
    re.M,
)


class BuildError(Exception):
    """The build output cannot be recorded as a clean build."""


def read_log(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


def compiler(log: str) -> str:
    found = re.match(r"This is (pdfTeX), Version (\S+) \(([^)]+)\)", log)
    if not found:
        raise BuildError("no pdfTeX banner in the log")
    return f"{found[1]} {found[2]} ({found[3]})"


def pages(log: str, name: str) -> int:
    # TeX wraps log lines at 79 characters, so join them first.
    found = re.search(rf"Output written on {name}\.pdf \((\d+) pages?", log.replace("\n", ""))
    if not found:
        raise BuildError(f"{name}.log does not report a written PDF")
    return int(found[1])


def build_manifest(root: Path) -> dict:
    paper = root / "paper"
    logs = {name: read_log(paper / f"{name}.log") for name in DOCUMENTS}
    warnings = {f"{name}.log": WARNING.findall(log) for name, log in logs.items()}
    if any(warnings.values()):
        lines = [f"{name}: {line}" for name, found in warnings.items() for line in found]
        raise BuildError("layout or reference warnings:\n  " + "\n  ".join(lines))

    inputs, figures = paper_inputs(root)
    sources = [root / rel for rel in sorted(set(PAPER_SOURCES) | inputs | figures)]
    for name in DOCUMENTS:
        built = (paper / f"{name}.pdf").stat().st_mtime_ns
        stale = [p.name for p in sources if p.stat().st_mtime_ns > built]
        if stale:
            raise BuildError(f"{name}.pdf is older than {', '.join(stale)}; rebuild the paper")

    artifacts: dict[str, dict] = {}
    for name in DOCUMENTS:
        artifacts[f"{name}.tex"] = {"sha256": canonical_digest(paper / f"{name}.tex")}
        artifacts[f"{name}.pdf"] = {
            "sha256": canonical_digest(paper / f"{name}.pdf"),
            "pages": pages(logs[name], name),
        }
    for rel in sorted(inputs | set(SNIPPETS)):
        artifacts[rel.removeprefix("paper/")] = {"sha256": canonical_digest(root / rel)}
    return {
        "compiler": compiler(logs["main"]),
        "command": "./scripts/compile-paper.ps1",
        "exit_status": 0,
        "artifacts": artifacts,
        "figures": {rel: {"sha256": canonical_digest(root / rel)} for rel in sorted(figures)},
        "layout_and_reference_warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    root = parser.parse_args(argv).root.resolve()
    try:
        manifest = build_manifest(root)
    except (BuildError, OSError, ValueError) as exc:
        print(f"build manifest not written: {exc}", file=sys.stderr)
        return 1
    path = root / "paper/build_manifest.json"
    path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
