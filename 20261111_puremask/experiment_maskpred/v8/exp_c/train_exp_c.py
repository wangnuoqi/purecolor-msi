"""Standalone Exp-C training entry point backed by shared V8 components."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from common.train import main


if __name__ == "__main__":
    default_branch = "c" if "--config" not in sys.argv else None
    main(default_config=ROOT / "config_exp_c_c.json",
         default_branch=default_branch)
