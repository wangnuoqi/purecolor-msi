"""Create the V3 bilateral-filtered input using Exp-E training parameters."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
FILTER = {"d": 7, "sigma_color": 40, "sigma_space": 5}


def bilateral_filter_rgb(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 RGB image with shape H,W,3")
    return cv2.bilateralFilter(rgb, FILTER["d"], FILTER["sigma_color"],
                              FILTER["sigma_space"])


def prepare(source: Path, output: Path, workers: int = 16) -> int:
    paths = sorted(source.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG images found in {source}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)

    def process(path: Path):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        filtered = bilateral_filter_rgb(rgb)
        Image.fromarray(filtered).save(output / path.name)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(tqdm(pool.map(process, paths), total=len(paths),
                  desc="V3 bilateral filter", unit="image"))

    metadata = {
        "source": str(source.resolve()),
        "images": len(paths),
        "filter": "opencv bilateralFilter",
        **FILTER,
    }
    (output / "filter_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "../../../data/v3/norm_srgb_v2_bilateral_filtered")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    count = prepare(args.input.resolve(), args.output.resolve(), args.workers)
    print(f"Filtered {count} images into {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
