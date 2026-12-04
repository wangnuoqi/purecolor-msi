"""V3 visualization for Exp-A using the unchanged V5 Exp-D inference path."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_d"))
from infer_exp_d import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-a-addv6-id-sampled/best.pt")
    parser.add_argument("--input", type=Path,
                        default=ROOT / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_norm_srgb_v2_exp_a_5x5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args(), expected_experiment="exp-a", label="exp-a")


if __name__ == "__main__":
    main()
