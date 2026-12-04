"""Compatibility entry point for the shared V8 trainer."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from common.train import (  # noqa: E402
    BRANCHES, REFERENCE_SAMPLING, checkpoint_hash, create_loader, evaluate,
    main, relation_outputs, resolve, run, validate_config,
)


if __name__ == "__main__":
    main()
