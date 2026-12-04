"""Train V7 Exp-C's 1x1-only UV relation model on bilateral inputs."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v6"))
sys.path.insert(0, str(ROOT.parent))
from exp_e.prepare_manifest import ensure_filtered_manifest
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
from train_exp_b import run as run_exp_b
from exp_c.model import ARCHITECTURE, UVRelation


def run(args):
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected architecture {ARCHITECTURE}")
    resolve = lambda key: ((config_path.parent / config[key]).resolve()
                           if not Path(config[key]).is_absolute()
                           else Path(config[key]))
    train_csv = resolve("train_csv")
    if train_csv.is_file():
        print(f"Reusing bilateral manifest: {train_csv}", flush=True)
    else:
        count, _ = ensure_filtered_manifest(
            resolve("source_manifest"), resolve("filtered_image_dir"),
            train_csv)
        print(f"Prepared bilateral manifest with {count} rows: {train_csv}",
              flush=True)
    run_exp_b(args, model_class=UVRelation,
              expected_architecture=ARCHITECTURE,
              validate_dataset_files=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_c.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/exp-c-1x1-bilateral")
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
