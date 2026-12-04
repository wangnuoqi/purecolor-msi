"""Train the Exp-B relation model from scratch on bilateral-filtered inputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V6 = ROOT.parent
sys.path.insert(0, str(V6))
sys.path.insert(0, str(V6.parent / "v5" / "exp_b"))
sys.path.insert(0, str(V6.parent / "v5" / "common"))

from exp_b.model import ContextUVRelation
from exp_e.model import ARCHITECTURE
from exp_e.prepare_manifest import ensure_filtered_manifest
from train_exp_b import run as run_exp_b
from uv_residual import pixel_uv


def run(args):
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected architecture {ARCHITECTURE}")
    resolve = lambda key: ((config_path.parent / config[key]).resolve()
                           if not Path(config[key]).is_absolute() else Path(config[key]))
    train_csv = resolve("train_csv")
    rows, created = ensure_filtered_manifest(
        resolve("source_manifest"), resolve("filtered_image_dir"), train_csv)
    if created:
        print(f"Prepared bilateral manifest with {rows} rows: {train_csv}", flush=True)
    run_exp_b(args, model_class=ContextUVRelation,
              expected_architecture=ARCHITECTURE, feature_fn=pixel_uv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_e.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
