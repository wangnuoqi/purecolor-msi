"""Redraw saved Exp-E V3 predictions with per-component area filtering."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_e.infer_exp_e import comparison_image, largest_outer_contours


def run(source: Path, display_dir: Path, output: Path, area_percent: float,
        opening_size: int, outer_contour: bool = False):
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    group_paths = sorted((source / "color_group_ids").glob("*.png"))
    if not group_paths:
        raise ValueError(f"No saved color groups in {source}")
    (output / "comparison").mkdir(parents=True)
    (output / "selected_masks").mkdir()
    records = []
    for path in tqdm(group_paths, desc="Exp-E area-filtered comparison", unit="image"):
        with Image.open(path) as image:
            groups = np.asarray(image, dtype=np.int32).copy()
        if outer_contour:
            with Image.open(source / "region_ids" / path.name) as image:
                proposals = np.asarray(image, dtype=np.int32).copy()
            groups = largest_outer_contours(groups, proposals)
        with Image.open(display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if display.shape[:2] != groups.shape:
            raise ValueError(f"JPG/group size mismatch: {path.name}")
        panel, mask, count = comparison_image(
            display, groups, groups, area_percent / 100, opening_size)
        panel.save(output / "comparison" / path.name)
        Image.fromarray(mask).save(output / "selected_masks" / path.name)
        records.append({"sample": path.name, "selected_regions": count,
                        "selected_pixels": int((mask > 0).sum())})
    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    original = json.loads((source / "summary.json").read_text())
    original.update({"source_predictions": str(source.resolve()),
                     "display": str(display_dir.resolve()),
                     "area_percent": area_percent,
                     "opening_size": opening_size,
                     "outer_contour": outer_contour,
                     "area_rule": ("each 4-connected color-group component >= "
                                   f"{area_percent:g}% of full image after "
                                   f"{opening_size}x{opening_size} opening"),
                     "images": len(records)})
    (output / "summary.json").write_text(json.dumps(original, indent=2) + "\n")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=root.parent / "results/v3_bilateral_exp_e_comparison")
    parser.add_argument("--display-dir", type=Path,
                        default=root / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=root.parent / "results/v3_bilateral_exp_e_area10_opening5")
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--outer-contour", action="store_true")
    args = parser.parse_args()
    if (not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1):
        parser.error("Invalid area-percent or opening-size")
    run(args.source.resolve(), args.display_dir.resolve(),
        args.output.resolve(), args.area_percent, args.opening_size,
        args.outer_contour)


if __name__ == "__main__":
    main()
