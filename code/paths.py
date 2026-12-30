"""Paths shared by local runs and Code Ocean capsules."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("PATHGRAD_DATA", ROOT / "data")).resolve()
RESULTS = Path(os.environ.get("PATHGRAD_RESULTS", ROOT / "results")).resolve()
