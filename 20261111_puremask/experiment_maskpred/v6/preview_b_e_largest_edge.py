"""Preview the largest filtered-input edge contour inside B/E predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from tqdm.auto import tqdm

from compare_ab_v3 import clean_large_regions, infer_full_groups, load_model, pixel_uv
from compare_v5d_v6bc_v3 import overlay
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation
from exp_e.model import ARCHITECTURE as E_ARCHITECTURE, RegionContextUVRelation
from preview_b_e_boundary_snap import linear_rgb_gradient


ROOT = Path(__file__).resolve().parent
CONNECTIVITY = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def rgb_edges(rgb: np.ndarray, minimum_length: int) -> tuple[np.ndarray, float]:
    strength = np.rint(linear_rgb_gradient(rgb) * 255).astype(np.uint8)
    threshold, binary = cv2.threshold(strength, 0, 255,
                                      cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    labels, _ = ndimage.label(joined > 0, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    return (labels > 0) & (sizes[labels] >= minimum_length), float(threshold)


def largest_edge_refine(regions: np.ndarray, edges: np.ndarray,
                        minimum_fraction: float = .1) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Fill the largest edge enclosure; drop only small exterior pieces."""
    minimum = int(np.ceil(regions.size * minimum_fraction))
    result = np.zeros(regions.shape, dtype=np.int32)
    selected_edges = np.zeros(regions.shape, dtype=np.uint8)
    enclosed_areas = []
    next_id = 0
    for region_id in range(1, int(regions.max()) + 1):
        original = (regions == region_id).astype(np.uint8)
        if not original.any():
            continue
        contours, _ = cv2.findContours((edges & (original > 0)).astype(np.uint8),
                                       cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            filled = np.zeros(regions.shape, dtype=np.uint8)
            cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)
            candidates.append((int(filled.sum()), contour, filled))
        if not candidates:
            next_id += 1
            result[original > 0] = next_id
            enclosed_areas.append(0)
            continue
        area, contour, filled = max(candidates, key=lambda item: item[0])
        enclosed_areas.append(area)
        cv2.drawContours(selected_edges, [contour], -1, 255, 1)
        if area < minimum:
            next_id += 1
            result[original > 0] = next_id
            continue
        outer_contours, _ = cv2.findContours(original, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
        envelope = np.zeros(regions.shape, dtype=np.uint8)
        cv2.drawContours(envelope, outer_contours, -1, 1, cv2.FILLED)
        inside = (filled > 0) & (envelope > 0)
        if int(inside.sum()) < minimum:
            next_id += 1
            result[original > 0] = next_id
            continue
        next_id += 1
        result[inside & (result == 0)] = next_id
        outside, count = ndimage.label((original > 0) & ~inside,
                                       structure=CONNECTIVITY)
        sizes = np.bincount(outside.ravel())
        for piece in range(1, count + 1):
            if sizes[piece] >= minimum:
                next_id += 1
                result[(outside == piece) & (result == 0)] = next_id
    return result, selected_edges, enclosed_areas


def contour_overlay(base: np.ndarray, selected: np.ndarray) -> Image.Image:
    image = base.copy()
    image[selected > 0] = (0, 255, 0)
    return Image.fromarray(image)


def render(display: np.ndarray, b_raw: np.ndarray, b_edge: np.ndarray,
           b_fixed: np.ndarray, e_raw: np.ndarray, e_edge: np.ndarray,
           e_fixed: np.ndarray, scale: int) -> Image.Image:
    height, width = b_raw.shape
    panels = (Image.fromarray(display), overlay(display, b_raw, .45),
              contour_overlay(display, b_edge), overlay(display, b_fixed, .45),
              overlay(display, e_raw, .45), contour_overlay(display, e_edge),
              overlay(display, e_fixed, .45))
    titles = ("JPG", "B raw", "B edge", "B fixed", "E raw", "E edge", "E fixed")
    canvas = Image.new("RGB", (len(panels) * width * scale, height * scale + 28),
                       "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, image) in enumerate(zip(titles, panels)):
        draw.text((index * width * scale + 4, 8), title, fill="black")
        canvas.paste(image.resize((width * scale, height * scale),
                                  Image.Resampling.NEAREST),
                     (index * width * scale, 28))
    return canvas


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    device = torch.device(args.device)
    b_model, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                                 ContextUVRelation, device)
    e_model, e_info = load_model(args.e_checkpoint, E_ARCHITECTURE, "exp-e",
                                 RegionContextUVRelation, device)
    paths = sorted(args.b_input.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG inputs in {args.b_input}")
    indices = np.linspace(0, len(paths) - 1, min(args.count, len(paths)), dtype=int)
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True)
    records = []
    for index in tqdm(indices, desc="Preview largest B/E edges", unit="image"):
        path = paths[index]
        with Image.open(path) as image:
            b_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.e_input / path.name) as image:
            e_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if b_rgb.shape != e_rgb.shape or display.shape != b_rgb.shape:
            raise ValueError(f"Input size mismatch: {path.name}")
        edges, threshold = rgb_edges(e_rgb, args.min_edge_pixels)
        results = []
        for model, rgb in ((b_model, b_rgb), (e_model, e_rgb)):
            features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None]
                                .float().to(device) / 255, "srgb")
            groups = infer_full_groups(model, features, args.chunk, .5)
            regions = clean_large_regions(groups, .1, 5)
            fixed, contour, areas = largest_edge_refine(regions, edges)
            results.extend((regions, contour, fixed))
            records.append({"sample": path.name, "model": "B" if model is b_model else "E",
                            "regions": int(regions.max()),
                            "largest_edge_areas": areas,
                            "selected_edge_pixels": int((contour > 0).sum()),
                            "fixed_pixels": int((fixed > 0).sum())})
        render(display, *results, args.scale).save(comparison / path.name)
    (args.output / "summary.json").write_text(json.dumps({
        "images": len(indices), "b": b_info, "e": e_info,
        "b_input": str(args.b_input.resolve()),
        "edge_and_e_input": str(args.e_input.resolve()),
        "base_cleanup": "Exp-B 5x5 opening, connected components >=10% of full image",
        "edge": "linear RGB Sobel magnitude, Otsu threshold, 3x3 close",
        "largest_edge": "largest filled contour by pixel area within each predicted region",
        "postprocess": "fill largest edge interior if >=10%; keep exterior pieces >=10%",
        "selected_edges": "green outlines in B edge and E edge panels",
        "per_image": records,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-checkpoint", type=Path,
                        default=ROOT / "exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt")
    parser.add_argument("--e-checkpoint", type=Path,
                        default=ROOT / "exp_e/runs/exp-e-addv6-bilateral-exp-b/best.pt")
    parser.add_argument("--b-input", type=Path,
                        default=ROOT / "../../data/v3/norm_srgb_v2")
    parser.add_argument("--e-input", type=Path,
                        default=ROOT / "../../data/v3/norm_srgb_v2_bilateral_filtered")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_b_e_largest_edge_preview")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--min-edge-pixels", type=int, default=8)
    args = parser.parse_args()
    if args.count < 1 or args.chunk < 1 or args.scale < 1 or args.min_edge_pixels < 1:
        parser.error("Invalid preview settings")
    run(args)


if __name__ == "__main__":
    main()
