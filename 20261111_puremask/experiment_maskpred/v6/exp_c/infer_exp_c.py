"""V3 inference for Exp-C's 3x3-only UV and luminance relation model."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_d"))
from infer_exp_d import run
sys.path.insert(0, str(ROOT.parent))
from common.features import pixel_uv_luminance
from exp_c.model import ARCHITECTURE, UVLuminanceRelation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-c-addv6-uv-luminance-3x3-only/best.pt")
    parser.add_argument("--input", type=Path, default=ROOT / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path, default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_norm_srgb_v2_exp_c_3x3_only_5x5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args(), model_class=UVLuminanceRelation,
        expected_architecture=ARCHITECTURE, expected_experiment="exp-c",
        label="exp-c", feature_fn=pixel_uv_luminance)


if __name__ == "__main__":
    main()
