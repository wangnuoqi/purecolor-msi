"""Exp-C: train a 3x3-only UV and linear-luminance relation model."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
from train_exp_b import run
from common.features import pixel_uv_luminance
from exp_c.model import ARCHITECTURE, UVLuminanceRelation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_c.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/exp-c-addv6-uv-luminance-3x3-only")
    parser.add_argument("--device")
    run(parser.parse_args(), model_class=UVLuminanceRelation,
        expected_architecture=ARCHITECTURE, feature_fn=pixel_uv_luminance)


if __name__ == "__main__":
    main()
