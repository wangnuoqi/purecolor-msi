"""Render V4-style comparison panels from saved Exp-C predictions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from comparison import paired_display, render_comparison


def run(args):
    results = args.results.resolve()
    display_dir = args.display_dir.resolve()
    comparison_dir = results / "comparison"
    comparison_dir.mkdir(exist_ok=True)
    with (results / "per_image.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = rows[args.start:args.start + args.limit if args.limit is not None else None]
    for row in tqdm(rows, desc="JPG comparison", unit="image"):
        stem = Path(row["sample"]).stem
        base = paired_display(Path(row["sample"]), display_dir)
        with Image.open(results / "clean_regions" / f"{stem}.png") as image:
            regions = np.asarray(image).copy()
        target = comparison_dir / f"{stem}.png"
        if target.exists() and not args.overwrite:
            raise FileExistsError(f"Comparison already exists: {target}; use --overwrite")
        temporary = target.with_name(f"{stem}.tmp.png")
        render_comparison(base, regions, args.alpha).save(temporary)
        temporary.replace(target)
    print(f"Saved {len(rows)} JPG comparisons to {comparison_dir}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=root / "results/v3_norm_srgb_v2_latest_epoch18")
    parser.add_argument("--display-dir", type=Path, default=root / "../../../data/v3/jpg")
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1 or args.start < 0 or
            not 0 <= args.alpha <= 1):
        parser.error("limit must be positive, start nonnegative, and alpha in [0,1]")
    run(args)


if __name__ == "__main__":
    main()
