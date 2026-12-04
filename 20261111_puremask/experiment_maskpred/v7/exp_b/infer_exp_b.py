"""Render V7 Exp-B comparisons on raw V3 inputs."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_d"))
from infer_exp_d import run
sys.path.insert(0, str(ROOT.parent))
from exp_b.model import ARCHITECTURE, ContextUVRelation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-b-5x5-parallel/best.pt")
    parser.add_argument("--input", type=Path,
                        default=ROOT / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_norm_srgb_v2_exp_b_5x5_parallel")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cluster-workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            not 0 <= args.alpha <= 1 or args.chunk < 1 or
            args.cluster_workers < 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args, model_class=ContextUVRelation,
        expected_architecture=ARCHITECTURE, expected_experiment="exp-b",
        label="V7 Exp-B 1x1+3x3+5x5")


if __name__ == "__main__":
    main()
