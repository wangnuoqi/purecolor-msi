"""Compatibility exports for data code shared by V8 experiments."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from common.data import *  # noqa: F401,F403,E402
