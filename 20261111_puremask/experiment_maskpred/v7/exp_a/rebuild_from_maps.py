"""Rebuild V7 comparisons from saved B/E maps without rerunning either model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from preview import DROP_FRACTION, MIN_ADDITION_FRACTION, save_fusion


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]


def run(source: Path, output: Path,
        comparison_only: bool = False, resume: bool = False) -> None:
    triptych = (EXPERIMENT / "v6/results/"
                "v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych/comparison")
    display_dir = EXPERIMENT.parent / "data/v3/jpg"
    source_info = json.loads((source / "summary.json").read_text())
    protocol = json.loads((triptych.parent / "summary.json").read_text())
    if (source_info["source_triptych"] != str(triptych.resolve()) or
            protocol["exp_b"]["epoch"] != 50 or
            protocol["exp_e"]["epoch"] != 85):
        raise ValueError("Source maps or V6 checkpoint selection differ")
    stems = sorted(path.stem for path in (source / "b_region_ids").glob("*.png"))
    if not stems or len(stems) != 834:
        raise ValueError(f"Expected 834 saved B maps, found {len(stems)}")
    if set(stems) != {path.stem for path in (source / "e_region_ids").glob("*.png")}:
        raise ValueError("Saved B/E region map sets differ")
    output.mkdir(parents=True, exist_ok=resume)
    folders = ("comparison",) if comparison_only else (
        "comparison", "fused_region_ids", "masks", "records")
    for folder in folders:
        (output / folder).mkdir(exist_ok=resume)
    summary = {
        "source_maps": str(source.resolve()),
        "source_triptych": str(triptych.resolve()),
        "requires_source_overlap": True,
        "addition_area": "per_source_region",
        "display_colors": "preserve_b_colors_and_use_overlap_ratio_for_additions",
        "drop_addition_fraction_of_image": DROP_FRACTION,
        "min_addition_fraction_of_image": MIN_ADDITION_FRACTION,
        "images": len(stems),
        "added_pixels": 0,
        "dropped_pixels": 0,
        "images_with_additions": 0,
    }
    run_info = {key: summary[key] for key in (
        "source_maps", "source_triptych", "requires_source_overlap", "addition_area",
        "display_colors", "drop_addition_fraction_of_image", "min_addition_fraction_of_image")}
    run_info["comparison_only"] = comparison_only
    run_path = output / "run.json"
    if run_path.is_file():
        if json.loads(run_path.read_text()) != run_info:
            raise ValueError("Resume settings differ from the existing run")
    elif any((output / "comparison").iterdir()):
        raise ValueError("Use a fresh output directory for the new comparison format")
    else:
        run_path.write_text(json.dumps(run_info, indent=2) + "\n")

    for index, stem in enumerate(stems, 1):
        comparison_path = output / "comparison" / f"{stem}.png"
        region_path = output / "fused_region_ids" / f"{stem}.png"
        mask_path = output / "masks" / f"{stem}.png"
        record_path = output / "records" / f"{stem}.json"
        paths = (comparison_path,) if comparison_only else (
            comparison_path, region_path, mask_path, record_path)
        if resume and all(path.is_file() for path in paths):
            if comparison_only:
                continue
            record = json.loads(record_path.read_text())
        else:
            maps = []
            for side in ("b", "e"):
                with Image.open(source / f"{side}_region_ids" / f"{stem}.png") as image:
                    maps.append(np.array(image, dtype=np.int32))
            record = save_fusion(
                triptych / f"{stem}.png", display_dir / f"{stem}.jpg",
                comparison_path, *maps,
                region_path=None if comparison_only else region_path,
                mask_path=None if comparison_only else mask_path,
            )
            if not comparison_only:
                record["sample"] = stem
                record_path.write_text(json.dumps(record, indent=2) + "\n")
        summary["dropped_pixels"] += record["dropped_pixels"]
        summary["added_pixels"] += record["added_pixels"]
        summary["images_with_additions"] += record["added_pixels"] > 0
        if index % 100 == 0 or index == len(stems):
            print(f"Rebuilt {index}/{len(stems)}", flush=True)
    if not comparison_only:
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(run_info if comparison_only else summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "results/v6_exact_maps")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/all_834_comparison_drop20_min5")
    parser.add_argument("--comparison-only", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Keep existing comparison PNGs and render missing ones")
    args = parser.parse_args()
    run(args.source, args.output,
        args.comparison_only, args.resume)


if __name__ == "__main__":
    main()
