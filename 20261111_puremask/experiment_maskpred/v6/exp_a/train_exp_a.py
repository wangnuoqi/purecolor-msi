"""Exp-A: unchanged V5 Exp-D training on addv6 instance IDs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v5" / "exp_b"))
from train_exp_b import run


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config_exp_a.json")
    parser.add_argument("--output", type=Path, default=root / "runs/exp-a-addv6-id-sampled")
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
