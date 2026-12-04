"""Exp-D: train B's 1x1+3x3 relation model with UV and linear luminance."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
from train_exp_b import run
from common.features import pixel_uv_luminance
from exp_d.model import ARCHITECTURE, ContextUVLuminanceRelation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_d.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/exp-d-addv6-uv-luminance-1x1-3x3")
    parser.add_argument("--device")
    run(parser.parse_args(), model_class=ContextUVLuminanceRelation,
        expected_architecture=ARCHITECTURE, feature_fn=pixel_uv_luminance)


if __name__ == "__main__":
    main()
