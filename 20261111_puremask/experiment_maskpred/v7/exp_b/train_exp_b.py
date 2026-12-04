"""Train V7 Exp-B with 1x1, 3x3 and parallel 5x5 UV views."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
from train_exp_b import run as run_relation_training
from model import ARCHITECTURE, ContextUVRelation


def run(args):
    run_relation_training(args, model_class=ContextUVRelation,
                          expected_architecture=ARCHITECTURE,
                          validate_dataset_files=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_b.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/exp-b-5x5-parallel")
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true",
                        help="resume from latest.pt in the output directory")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
