"""Keep ``ml/src`` ahead of ``scripts`` on ``sys.path`` for the whole test run.

Several command line wrappers in ``scripts/`` share their name with the module they drive in
``ml/src`` (``r4_cascade``, ``r4_history``, ``rt3_analyses``, ``alert_audit`` and others).
Some tests, and some scripts they import, put ``scripts/`` at the front of ``sys.path``, so a
later ``import r4_cascade`` would silently load the wrapper. The order is restored before
each test module is imported and before each test runs. Tests that want a wrapper itself
load it by file path under another name.
"""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _src_first() -> None:
    if sys.path[:1] != [SRC]:
        sys.path[:] = [SRC, *(entry for entry in sys.path if entry != SRC)]


_src_first()


def pytest_collectstart(collector) -> None:
    _src_first()


def pytest_runtest_setup(item) -> None:
    _src_first()
