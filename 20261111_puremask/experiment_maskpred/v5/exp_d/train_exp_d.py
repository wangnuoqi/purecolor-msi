"""Train the unchanged Exp-B model on addv4 illumination data."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp_b"))
from train_exp_b import run


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config_exp_d.json")
    parser.add_argument("--output", type=Path, default=root / "runs/exp-d-addv4-id-sampled")
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
