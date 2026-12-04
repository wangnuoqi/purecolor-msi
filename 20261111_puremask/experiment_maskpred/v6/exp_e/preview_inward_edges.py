"""Preview edge-guided inward trimming of Exp-E regions on filtered V3 inputs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.segmentation import (inverse_gaussian_gradient,
                                  morphological_geodesic_active_contour)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_e.infer_exp_e import select_large_components


ROOT = Path(__file__).resolve().parent


def edge_map(rgb: np.ndarray) -> np.ndarray:
    srgb = rgb.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92,
                      ((srgb + .055) / 1.055) ** 2.4)
    brightness = linear.mean(axis=2)
    return inverse_gaussian_gradient(brightness, alpha=100, sigma=1)


def inward_trim(components: np.ndarray, edge_stop: np.ndarray,
                iterations: int) -> np.ndarray:
    trimmed = np.zeros(components.shape, dtype=np.int32)
    for component in range(1, int(components.max()) + 1):
        original = components == component
        evolved = morphological_geodesic_active_contour(
            edge_stop, iterations, init_level_set=original,
            smoothing=1, balloon=0)
        core = ndimage.distance_transform_edt(original) > iterations
        trimmed[original & ((evolved > 0) | core)] = component
    cleaned = select_large_components(trimmed, .1, 3)
    result = np.zeros_like(components)
    for component in range(1, int(components.max()) + 1):
        original = components == component
        retained = original & (cleaned > 0)
        if int(retained.sum()) < .8 * int(original.sum()):
            result[original] = component
        else:
            result[retained] = component
    return result


def color_overlay(base: np.ndarray, regions: np.ndarray) -> np.ndarray:
    result = base.astype(np.float32).copy()
    for component in range(1, int(regions.max()) + 1):
        tint = np.array(((component * 97) % 255, (component * 53 + 80) % 255,
                         (component * 151 + 40) % 255), dtype=np.float32)
        support = regions == component
        result[support] = .5 * result[support] + .5 * tint
    return np.rint(result).clip(0, 255).astype(np.uint8)


def render(display: np.ndarray, raw: np.ndarray, edge_stop: np.ndarray,
           one: np.ndarray, two: np.ndarray, scale: int) -> Image.Image:
    height, width = raw.shape
    edge_view = display.astype(np.float32).copy()
    strength = (1 - edge_stop).clip(0, 1)[..., None]
    edge_view = edge_view * (1 - .8 * strength) + np.array((0, 255, 255)) * (.8 * strength)
    panels = (display, color_overlay(display, raw),
              edge_view.round().astype(np.uint8), color_overlay(display, one),
              color_overlay(display, two))
    titles = ("JPG", "E raw", "Edge", "In 1", "In 2")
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
    summary = json.loads((args.source / "summary.json").read_text())
    filtered_dir = Path(summary["input"])
    paths = sorted((args.source / "color_group_ids").glob("*.png"))
    if not paths:
        raise ValueError(f"No saved Exp-E color groups in {args.source}")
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
        if display.shape != filtered.shape or groups.shape != filtered.shape[:2]:
            raise ValueError(f"Input size mismatch: {path.name}")
        raw = select_large_components(groups, .1, 3)
        stop = edge_map(filtered)
        one = inward_trim(raw, stop, 1)
        two = inward_trim(raw, stop, 2)
        render(display, raw, stop, one, two, args.scale).save(comparison / path.name)
        records.append({"sample": path.name, "raw_pixels": int(np.count_nonzero(raw)),
                        "in_1_pixels": int(np.count_nonzero(one)),
                        "in_2_pixels": int(np.count_nonzero(two))})
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps({
        "source": str(args.source.resolve()), "filtered_input": str(filtered_dir.resolve()),
        "images": len(records), "method": "morphological geodesic active contour",
        "edge": "inverse Gaussian gradient of mean linear RGB, alpha=100, sigma=1",
        "balloon": 0, "smoothing": 1, "iterations": [1, 2],
        "direction": "clip to original mask and preserve its core beyond the inward band",
        "fallback": "keep original component if trim plus cleanup removes over 20%",
        "opening_size": 3, "area_percent": 10,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT.parent / "results/v3_bilateral_exp_e_group_first_area10_opening3")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "results/v3_bilateral_exp_e_inward_preview")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.scale < 1:
        parser.error("Count and scale must be positive")
    run(args)


if __name__ == "__main__":
    main()
