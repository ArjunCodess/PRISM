"""Run the time-ordered proxy validation and write ``experiments/temporal_proxy.json``.

    python scripts/temporal_proxy.py
    python scripts/temporal_proxy.py --output <path> --compare experiments/temporal_proxy.json

Needs ``data/raw/train_data.zip``. See ``docs/TEMPORAL_PROXY.md``.
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

# Imported by name at run time: this wrapper shares the module's name, so a static
# ``import temporal_proxy`` would resolve to the wrapper itself under a type checker.
temporal_proxy = importlib.import_module("temporal_proxy")

if __name__ == "__main__":
    sys.exit(temporal_proxy.main())
