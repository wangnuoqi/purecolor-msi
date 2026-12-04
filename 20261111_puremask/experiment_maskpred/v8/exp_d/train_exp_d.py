"""Standalone Exp-D branch trainer backed by shared V8 components."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from common.train import main


if __name__ == "__main__":
    main()
