"""Render V7 Exp-C comparisons on bilateral-filtered V3 inputs."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_d"))
from infer_exp_d import run
sys.path.insert(0, str(ROOT.parent))
from exp_c.model import ARCHITECTURE, UVRelation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-c-1x1-bilateral/best.pt")
    parser.add_argument("--input", type=Path,
                        default=ROOT / "../../../data/v3/norm_srgb_v2_bilateral_filtered")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_bilateral_exp_c_1x1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            not 0 <= args.alpha <= 1 or args.chunk < 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args, model_class=UVRelation, expected_architecture=ARCHITECTURE,
        expected_experiment="exp-c", label="V7 Exp-C 1x1 | bilateral")


if __name__ == "__main__":
    main()
