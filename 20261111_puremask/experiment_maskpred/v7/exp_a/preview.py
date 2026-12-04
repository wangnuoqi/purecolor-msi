"""Preview V6 B/E fusion using B region colors."""
from __future__ import annotations

import argparse
import colorsys
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
EXPERIMENT = V7.parent
CASES = ("000086_IMG20251226160216", "000088_IMG20251226160221")
DROP_FRACTION = .2
MIN_ADDITION_FRACTION = .05

def fuse_regions(b: np.ndarray, source: np.ndarray, *, open_additions: bool = False):
    """Keep additions of 5–20% from source regions overlapping B."""
    if b.shape != source.shape or b.ndim != 2:
        raise ValueError("Region map dimensions must match")
    min_pixels = math.ceil(b.size * MIN_ADDITION_FRACTION)
    max_pixels = math.floor(b.size * DROP_FRACTION)
    fused = b.astype(np.int32).copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)) if open_additions else None
    next_id = int(b.max(initial=0)) + 1
    for source_id in np.unique(source[(source > 0) & (b > 0)]):
        extension = (source == source_id) & (b == 0)
        if kernel is not None:
            opened = cv2.morphologyEx(extension.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            extension &= opened != 0
        if min_pixels <= np.count_nonzero(extension) <= max_pixels:
            fused[extension] = next_id
            next_id += 1
    return fused, (b == 0) & (fused > 0)


def fusion_display_regions(b: np.ndarray, source: np.ndarray, fused: np.ndarray,
                           *, new_color_above_source_fraction: float = 1.0) -> np.ndarray:
    """Keep B colors and assign colors to accepted additions."""
    visible = b.astype(np.int32).copy()
    extension = (b == 0) & (fused > 0)
    for source_id in np.unique(source[extension]):
        source_region = source == source_id
        added = extension & source_region
        base_ids, counts = np.unique(b[source_region & (b > 0)], return_counts=True)
        if not base_ids.size:
            continue
        largest = counts.argmax()
        has_large_source = (np.count_nonzero(source_region) >
                            b.size * new_color_above_source_fraction)
        if has_large_source or 5 * int(counts[largest]) < 2 * np.count_nonzero(added):
            visible[added] = fused[added]
        else:
            visible[added] = base_ids[largest]
    return visible


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def region_overlay(display: np.ndarray, regions: np.ndarray):
    result = display.astype(np.float32).copy()
    for region_id in np.unique(regions):
        if region_id == 0:
            continue
        hue = ((int(region_id) - 1) * .61803398875 + .08) % 1
        color = np.asarray(colorsys.hsv_to_rgb(hue, .85, 1)) * 255
        selected = regions == region_id
        result[selected] = .55 * result[selected] + .45 * color
    return Image.fromarray(np.rint(result).clip(0, 255).astype(np.uint8))


def render_comparison(original: Image.Image, display: np.ndarray,
                      regions: np.ndarray, scale: int = 3):
    height, width = regions.shape
    panel_width = width * scale
    if original.size != (3 * panel_width, height * scale + 28):
        raise ValueError("V6 comparison dimensions differ from final region maps")
    canvas = Image.new("RGB", (4 * panel_width, original.height), "white")
    canvas.paste(original.convert("RGB"))
    ImageDraw.Draw(canvas).text((3 * panel_width + 4, 8), "V7 fused", fill="black")
    panel = region_overlay(display, regions).resize(
        (panel_width, height * scale), Image.Resampling.NEAREST)
    canvas.paste(panel, (3 * panel_width, 28))
    return canvas


def save_fusion(original_path, display_path, comparison_path, b, e,
                *, region_path=None, mask_path=None):
    fused, added = fuse_regions(b, e)
    with Image.open(original_path) as original:
        regions = fusion_display_regions(b, e, fused)
        panel = render_comparison(original, read_rgb(display_path), regions)
    added_pixels = int(added.sum())
    dropped_pixels = int(((b == 0) & (e > 0)).sum()) - added_pixels
    if region_path is not None:
        Image.fromarray(fused.astype(np.uint16)).save(region_path)
        Image.fromarray((fused > 0).astype(np.uint8) * 255).save(mask_path)
    panel.save(comparison_path)
    return {
        "b_pixels": int((b > 0).sum()),
        "e_pixels": int((e > 0).sum()),
        "added_pixels": added_pixels,
        "dropped_pixels": dropped_pixels,
        "fused_pixels": int((fused > 0).sum()),
    }


def run(output: Path, overwrite: bool = False):
    source = ROOT / "results/v6_exact_maps"
    triptych = EXPERIMENT / "v6/results/v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych/comparison"
    data = EXPERIMENT.parent / "data/v3"
    metadata = json.loads((source / "summary.json").read_text())
    if (metadata["source_triptych"] != str(triptych.resolve()) or
            metadata["images"] != 834):
        raise ValueError("Source maps do not match the selected V6 final visualization")
    output.mkdir(parents=True, exist_ok=overwrite)
    comparison = output / "comparison"
    comparison.mkdir(exist_ok=overwrite)
    records = {}
    for stem in CASES:
        b = np.asarray(Image.open(source / "b_region_ids" / f"{stem}.png"),
                       dtype=np.int32)
        e = np.asarray(Image.open(source / "e_region_ids" / f"{stem}.png"),
                       dtype=np.int32)
        records[stem] = save_fusion(
            triptych / f"{stem}.png", data / "jpg" / f"{stem}.jpg",
            comparison / f"{stem}.png", b, e,
            region_path=output / f"{stem}_region_ids.png",
            mask_path=output / f"{stem}_mask.png",
        )
    summary = {
        "source_maps": str(source.resolve()),
        "source_triptych": str(triptych.parent.resolve()),
        "addition_area": "per_source_region",
        "display_colors": "preserve_b_colors_and_use_overlap_ratio_for_additions",
        "requires_source_overlap": True,
        "drop_addition_fraction_of_image": DROP_FRACTION,
        "min_addition_fraction_of_image": MIN_ADDITION_FRACTION,
        "cases": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/two_case_preview_drop20_min5")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace previously generated two-case preview files")
    args = parser.parse_args()
    run(args.output, args.overwrite)


if __name__ == "__main__":
    main()
