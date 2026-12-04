"""Preview filling large edge-bounded cells inside Exp-E regions."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_e.infer_exp_e import select_large_components
from exp_e.preview_inward_edges import color_overlay, edge_map


ROOT = Path(__file__).resolve().parent
CONNECTIVITY = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def binary_edges(edge_stop: np.ndarray, minimum_length: int = 8) -> tuple[np.ndarray, float]:
    strength = np.rint((1 - edge_stop).clip(0, 1) * 255).astype(np.uint8)
    threshold, binary = cv2.threshold(strength, 0, 255,
                                      cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, KERNEL)
    labels, _ = ndimage.label(joined > 0, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    return (labels > 0) & (sizes[labels] >= minimum_length), float(threshold)


def fill_large_edge_cells(regions: np.ndarray, edges: np.ndarray,
                          minimum_fraction: float = .1) -> np.ndarray:
    """Use region exteriors to close gaps, then fill only large interior cells."""
    minimum = int(np.ceil(regions.size * minimum_fraction))
    result = np.zeros(regions.shape, dtype=np.int32)
    next_id = 0
    for region_id in range(1, int(regions.max()) + 1):
        original = (regions == region_id).astype(np.uint8)
        if not original.any():
            continue
        contours, _ = cv2.findContours(original, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            exterior = np.zeros_like(original)
            cv2.drawContours(exterior, [contour], -1, 1, thickness=cv2.FILLED)
            if int(exterior.sum()) < minimum:
                continue
            cells, count = ndimage.label((exterior > 0) & ~edges,
                                         structure=CONNECTIVITY)
            sizes = np.bincount(cells.ravel())
            kept = [cell for cell in range(1, count + 1) if sizes[cell] >= minimum]
            if not kept:
                continue
            local = np.zeros(regions.shape, dtype=np.int32)
            for cell in kept:
                next_id += 1
                local[cells == cell] = next_id
            edge_pixels = (exterior > 0) & (cells == 0)
            if edge_pixels.any():
                nearest = ndimage.distance_transform_edt(
                    local == 0, return_distances=False, return_indices=True)
                local[edge_pixels] = local[tuple(nearest)][edge_pixels]
            result[(local > 0) & (result == 0)] = local[(local > 0) & (result == 0)]
    return result


def render(display: np.ndarray, filtered: np.ndarray, raw: np.ndarray,
           edges: np.ndarray, filled: np.ndarray, scale: int) -> Image.Image:
    height, width = raw.shape
    edge_view = display.copy()
    edge_view[edges] = (0, 255, 255)
    changed = color_overlay(display, filled)
    added = (filled > 0) & (raw == 0)
    removed = (raw > 0) & (filled == 0)
    changed[added] = (0, 255, 0)
    changed[removed] = (255, 0, 0)
    panels = (display, filtered, color_overlay(display, raw), edge_view,
              color_overlay(display, filled), changed)
    titles = ("JPG", "Filter", "E raw", "Edge", "Filled", "Delta")
    canvas = Image.new("RGB", (len(panels) * width, height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, panel) in enumerate(zip(titles, panels)):
        draw.text((index * width + 2, 4), title, fill="black")
        canvas.paste(Image.fromarray(panel), (index * width, 22))
    return canvas.resize((canvas.width * scale, canvas.height * scale),
                         Image.Resampling.NEAREST)


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    source_info = json.loads((args.source / "summary.json").read_text())
    filtered_dir = Path(source_info["input"])
    paths = sorted((args.source / "color_group_ids").glob("*.png"))
    if not paths:
        raise ValueError(f"No saved Exp-E groups in {args.source}")
    indices = np.linspace(0, len(paths) - 1, min(args.count, len(paths)), dtype=int)
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True)
    records = []
    for index in indices:
        path = paths[index]
        with Image.open(path) as image:
            groups = np.asarray(image, dtype=np.int32).copy()
        with Image.open(filtered_dir / path.name) as image:
            filtered = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if filtered.shape != display.shape or groups.shape != display.shape[:2]:
            raise ValueError(f"Input size mismatch: {path.name}")
        raw = select_large_components(groups, args.area_percent / 100, 3)
        edges, threshold = binary_edges(edge_map(filtered), args.min_edge_pixels)
        filled = fill_large_edge_cells(raw, edges, args.area_percent / 100)
        render(display, filtered, raw, edges, filled, args.scale).save(
            comparison / path.name)
        records.append({"sample": path.name, "edge_threshold": threshold,
                        "raw_pixels": int(np.count_nonzero(raw)),
                        "filled_pixels": int(np.count_nonzero(filled)),
                        "added_pixels": int(np.count_nonzero((filled > 0) & (raw == 0))),
                        "removed_pixels": int(np.count_nonzero((raw > 0) & (filled == 0)))})
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps({
        "images": len(records), "source": str(args.source.resolve()),
        "filtered_input": str(filtered_dir.resolve()),
        "edge": "Otsu on inverse Gaussian gradient of mean linear RGB",
        "edge_close": "3x3 ellipse", "min_edge_pixels": args.min_edge_pixels,
        "boundary": "Exp-E exterior closes long gaps in the edge map",
        "rule": "fill edge-bounded interior cells >=10% of image; discard smaller cells",
        "area_percent": args.area_percent, "opening_size": 3,
        "delta": "green added, red removed",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT.parent / "results/v3_bilateral_exp_e_group_first_area10_opening3")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "results/v3_bilateral_exp_e_edge_fill_preview")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--min-edge-pixels", type=int, default=8)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()
    if (args.count < 1 or args.min_edge_pixels < 1 or
            not 0 < args.area_percent <= 100 or args.scale < 1):
        parser.error("Invalid preview settings")
    run(args)


if __name__ == "__main__":
    main()
