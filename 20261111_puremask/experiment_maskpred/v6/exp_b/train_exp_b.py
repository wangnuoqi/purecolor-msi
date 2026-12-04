"""Exp-B: D-style ID relation training with 1x1 and 3x3 UV views."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
from train_exp_b import run
from model import ARCHITECTURE, ContextUVRelation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_b.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/exp-b-addv6-multiscale-1-3")
    parser.add_argument("--device")
    run(parser.parse_args(), model_class=ContextUVRelation,
        expected_architecture=ARCHITECTURE)


if __name__ == "__main__":
    main()
