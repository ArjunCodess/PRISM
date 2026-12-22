"""Run the red-team round 3 analyses (``ml/src/rt3_analyses.py``).

    .venv/r2/Scripts/python.exe scripts/rt3_analyses.py --stage fit
    .venv/r2/Scripts/python.exe scripts/rt3_analyses.py --stage report

The fit stage needs the raw ESA files and XGBoost; the report stage reads saved arrays only.
"""

import os
import sys
from pathlib import Path

# Single-threaded BLAS keeps the bootstrap sums identical from run to run.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import rt3_analyses  # noqa: E402

if __name__ == "__main__":
    rt3_analyses.main()
