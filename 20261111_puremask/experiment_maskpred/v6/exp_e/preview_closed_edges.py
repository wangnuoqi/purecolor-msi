"""Preview closed Otsu boundaries on already bilateral-filtered V3 inputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


ROOT = Path(__file__).resolve().parent
CONNECTIVITY = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def closed_edges(rgb: np.ndarray, min_edge_pixels: int) -> tuple[np.ndarray, np.ndarray, float]:
    srgb = rgb.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92,
                      ((srgb + .055) / 1.055) ** 2.4)
    brightness = np.rint(linear.mean(axis=2) * 255).astype(np.uint8)
    gx = cv2.Sobel(brightness, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(brightness, cv2.CV_32F, 0, 1, ksize=3)
    strength = np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)
    threshold, raw = cv2.threshold(strength, 0, 255,
                                   cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    joined = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, KERNEL)
    labels, count = ndimage.label(joined > 0, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    cleaned = ((labels > 0) & (sizes[labels] >= min_edge_pixels)).astype(np.uint8) * 255
    return raw, cleaned, float(threshold)


def enclosed_areas(edges: np.ndarray, minimum_area: int) -> tuple[np.ndarray, int]:
    labels, count = ndimage.label(edges == 0, structure=CONNECTIVITY)
    border = np.unique(np.concatenate((labels[0], labels[-1],
                                       labels[:, 0], labels[:, -1])))
    result = np.zeros(edges.shape, dtype=np.int32)
    next_id = 0
    for label in range(1, count + 1):
        if label in border:
            continue
        interior = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            filled = np.zeros_like(interior)
            cv2.drawContours(filled, [contour], -1, 1, thickness=cv2.FILLED)
            opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, KERNEL)
            pieces, piece_count = ndimage.label(opened > 0, structure=CONNECTIVITY)
            sizes = np.bincount(pieces.ravel())
            for piece in range(1, piece_count + 1):
                if sizes[piece] >= minimum_area:
                    next_id += 1
                    result[pieces == piece] = next_id
    return result, next_id


def contour_areas(edges: np.ndarray, minimum_area: int) -> tuple[np.ndarray, int]:
    """Fill outer contours of long edge networks, then filter their area."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros(edges.shape, dtype=np.int32)
    next_id = 0
    for contour in contours:
        filled = np.zeros(edges.shape, dtype=np.uint8)
        cv2.drawContours(filled, [contour], -1, 1, thickness=cv2.FILLED)
        opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, KERNEL)
        if int(opened.sum()) >= minimum_area:
            next_id += 1
            result[(opened > 0) & (result == 0)] = next_id
    return result, next_id


def edge_overlay(base: np.ndarray, edges: np.ndarray) -> np.ndarray:
    output = base.copy()
    output[edges > 0] = (0, 255, 255)
    return output


def area_overlay(base: np.ndarray, areas: np.ndarray) -> np.ndarray:
    output = base.astype(np.float32).copy()
    for label in range(1, int(areas.max()) + 1):
        tint = np.array(((label * 97) % 255, (label * 53 + 80) % 255,
                         (label * 151 + 40) % 255), dtype=np.float32)
        support = areas == label
        output[support] = .5 * output[support] + .5 * tint
    return np.rint(output).clip(0, 255).astype(np.uint8)


def render(display: np.ndarray, filtered: np.ndarray, raw: np.ndarray,
           cleaned: np.ndarray, enclosed: np.ndarray, contours: np.ndarray,
           scale: int) -> Image.Image:
    height, width = display.shape[:2]
    panels = (display, filtered, edge_overlay(display, raw),
              edge_overlay(display, cleaned), area_overlay(display, enclosed),
              area_overlay(display, contours))
    titles = ("JPG", "Filter", "Raw", "Clean", "Closed", "Contour")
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
    paths = sorted(args.input.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG inputs in {args.input}")
    indices = np.linspace(0, len(paths) - 1, min(args.count, len(paths)),
                          dtype=int)
    selected_paths = [paths[index] for index in indices]
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True)
    records = []
    for path in selected_paths:
        with Image.open(path) as image:
            filtered = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if display.shape != filtered.shape:
            raise ValueError(f"JPG/input size mismatch: {path.name}")
        raw, cleaned, threshold = closed_edges(filtered, args.min_edge_pixels)
        minimum = int(np.ceil(raw.size * args.area_percent / 100))
        enclosed, enclosed_count = enclosed_areas(cleaned, minimum)
        contours, contour_count = contour_areas(cleaned, minimum)
        render(display, filtered, raw, cleaned, enclosed, contours, args.scale).save(
            comparison / path.name)
        records.append({"sample": path.name, "otsu_threshold": threshold,
                        "raw_edge_pixels": int(np.count_nonzero(raw)),
                        "clean_edge_pixels": int(np.count_nonzero(cleaned)),
                        "closed_areas": enclosed_count,
                        "closed_pixels": int(np.count_nonzero(enclosed)),
                        "contour_areas": contour_count,
                        "contour_pixels": int(np.count_nonzero(contours))})
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps({
        "input": str(args.input.resolve()), "images": len(records),
        "brightness": "mean of three linear RGB channels after sRGB inverse transfer",
        "gradient": "Sobel 3x3 magnitude, Otsu threshold",
        "edge_close": "ellipse 3x3", "min_edge_pixels": args.min_edge_pixels,
        "closed_region_rule": "exclude border-connected interiors; fill external contours",
        "contour_rule": "fill external contours of cleaned edge networks",
        "area_percent": args.area_percent, "region_open": "ellipse 3x3",
        "total_closed_areas": sum(row["closed_areas"] for row in records),
        "total_contour_areas": sum(row["contour_areas"] for row in records)},
        indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "../../../data/v3/norm_srgb_v2_bilateral_filtered")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "results/v3_bilateral_closed_edge_preview")
    parser.add_argument("--count", type=int, default=10)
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
