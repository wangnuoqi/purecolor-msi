"""Debristle all >=10% Exp-B regions from cached full-image predictions."""
from __future__ import annotations

import argparse
import csv
import json
import colorsys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

from infer_exp_b_full import connected_components_by_color


def select_large_components(color_ids: np.ndarray, area_percent: float):
    components, _ = connected_components_by_color(color_ids)
    ids, counts = np.unique(components[components > 0], return_counts=True)
    min_pixels = int(np.ceil(area_percent / 100.0 * color_ids.size))
    selected = ids[counts >= min_pixels]
    return components, selected


def debristle_components(components: np.ndarray, selected_ids, min_pixels: int):
    output = np.zeros_like(components)
    records = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for component_id in selected_ids:
        original = components == component_id
        opened = cv2.morphologyEx(original.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
        reverted = not opened.any() or int(opened.sum()) < min_pixels
        result = original if reverted else opened
        output[result] = component_id
        records.append({
            "component_id": int(component_id),
            "original_pixels": int(original.sum()),
            "opening_pixels": int(opened.sum()),
            "output_pixels": int(result.sum()),
            "reverted": reverted,
        })
    return output, records


def overlay_mask(base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = base.astype(np.float32).copy()
    selected_ids = np.unique(mask[mask > 0])
    for index, component_id in enumerate(selected_ids):
        hue = (index * 0.61803398875 + 0.08) % 1.0
        color = np.asarray(colorsys.hsv_to_rgb(hue, 0.88, 1.0), dtype=np.float32) * 255
        selected = mask == component_id
        result[selected] = 0.30 * result[selected] + 0.70 * color
    return np.rint(result).clip(0, 255).astype(np.uint8)


def render_comparison(jpg: np.ndarray, raw: np.ndarray, cleaned: np.ndarray,
                      output: Path, stem: str, scale: int = 4) -> None:
    panels = (jpg, overlay_mask(jpg, raw), overlay_mask(jpg, cleaned))
    titles = ("JPG", "Original >=10% regions", "Debristled >=10% regions")
    h, w = raw.shape
    header = 28 * scale
    canvas = Image.new("RGB", (3 * w * scale, h * scale + header), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, panel) in enumerate(zip(titles, panels)):
        enlarged = cv2.resize(panel, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(enlarged), (index * w * scale, header))
        draw.text((index * w * scale + 8, 5), title, fill="black", stroke_width=0)
    canvas.save(output / "comparison" / f"{stem}.png")


def process_one(row, source, input_dir, jpg_dir, output, area_percent, max_loss_image_fraction):
    sample = row["sample"]
    stem = Path(sample).stem
    with np.load(source / "color_groups" / f"{stem}.npz") as data:
        color_ids = data["color_ids"].copy()
    components, selected_ids = select_large_components(color_ids, area_percent)
    min_pixels = int(np.ceil(area_percent / 100.0 * color_ids.size))
    original = np.zeros_like(components)
    selected_pixels = np.isin(components, selected_ids)
    original[selected_pixels] = components[selected_pixels]
    cleaned, component_records = debristle_components(components, selected_ids, min_pixels)

    jpg_path = jpg_dir / f"{stem}.jpg"
    with Image.open(jpg_path) as image:
        jpg = np.asarray(image.convert("RGB")).copy()
    if jpg.shape[:2] != color_ids.shape:
        raise ValueError(f"JPG/prediction dimensions differ for {sample}: {jpg.shape[:2]} vs {color_ids.shape}")

    raw_binary = original > 0
    cleaned_binary = cleaned > 0
    changed = int(np.count_nonzero(raw_binary != cleaned_binary))
    changed_fraction = changed / color_ids.size
    if changed_fraction > max_loss_image_fraction:
        cleaned = original.copy()
        cleaned_binary = raw_binary
    Image.fromarray(original.astype(np.uint16)).save(output / "original_region_ids" / f"{stem}.png")
    Image.fromarray(cleaned.astype(np.uint16)).save(output / "debristled_region_ids" / f"{stem}.png")
    Image.fromarray(raw_binary.astype(np.uint8) * 255).save(output / "original_masks" / f"{stem}.png")
    Image.fromarray(cleaned_binary.astype(np.uint8) * 255).save(output / "debristled_masks" / f"{stem}.png")
    render_comparison(jpg, original, cleaned, output, stem)
    return {
        "sample": sample,
        "jpg": str(jpg_path),
        "image_pixels": int(color_ids.size),
        "area_threshold_pixels": min_pixels,
        "selected_regions": int(len(selected_ids)),
        "original_selected_pixels": int(raw_binary.sum()),
        "debristled_selected_pixels": int(cleaned_binary.sum()),
        "changed_pixels_before_image_guard": changed,
        "changed_image_percent_before_guard": 100 * changed_fraction,
        "image_guard_reverted": changed_fraction > max_loss_image_fraction,
        "component_records": component_records,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", type=Path, default=
        root / "results/v3_norm_srgb_v2_full_10pct_final_colors")
    parser.add_argument("--output", type=Path, default=
        root / "results/v3_norm_srgb_v2_full_10pct_debristle_v2")
    parser.add_argument("--area-percent", type=float, default=10.0)
    parser.add_argument("--max-loss-image-fraction", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.max_loss_image_fraction < 1:
        parser.error("max-loss-image-fraction must lie in [0,1)")
    if args.workers < 1 or not 0 < args.area_percent <= 100:
        parser.error("workers must be positive and area-percent must lie in (0,100]")

    source = args.source_results.resolve()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output}")
    summary = json.loads((source / "summary.json").read_text())
    input_dir = Path(summary["input"])
    jpg_dir = input_dir.parent / "jpg"
    rows = list(csv.DictReader((source / "per_image.csv").open(newline="")))
    output.mkdir(parents=True, exist_ok=args.overwrite)
    for name in ("comparison", "original_region_ids", "debristled_region_ids",
                 "original_masks", "debristled_masks"):
        (output / name).mkdir(exist_ok=args.overwrite)

    def work(row):
        return process_one(row, source, input_dir, jpg_dir, output,
                           args.area_percent, args.max_loss_image_fraction)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(tqdm(executor.map(work, rows), total=len(rows),
                            desc=f"Debristle with {args.workers} workers"))

    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    archive_path = output / "comparison.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted((output / "comparison").glob("*.png")):
            archive.write(path, path.relative_to(output))
    result_summary = {
        "source_results": str(source),
        "checkpoint": summary["checkpoint"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "images": len(records),
        "operation": "one cv2 MORPH_OPEN with 3x3 elliptical kernel, applied independently to every original >=10% connected region",
        "area_threshold_percent": args.area_percent,
        "workers": args.workers,
        "max_loss_image_fraction": args.max_loss_image_fraction,
        "fallback": "restore a component if opening would reduce it below the original 10% image-area threshold; restore all regions in an image if total changed pixels exceed the configured fraction",
        "total_selected_regions": int(sum(record["selected_regions"] for record in records)),
        "images_reverted_by_guard": int(sum(record["image_guard_reverted"] for record in records)),
        "mean_selected_regions_per_image": float(np.mean([record["selected_regions"] for record in records])),
        "mean_original_mask_pixels": float(np.mean([record["original_selected_pixels"] for record in records])),
        "mean_output_mask_pixels": float(np.mean([record["debristled_selected_pixels"] for record in records])),
    }
    (output / "summary.json").write_text(json.dumps(result_summary, indent=2) + "\n")
    print(json.dumps(result_summary, indent=2))


if __name__ == "__main__":
    main()
