"""Preview closed B/E region outlines snapped to nearby image edges."""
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


ROOT = Path(__file__).resolve().parent


def linear_rgb_gradient(rgb: np.ndarray) -> np.ndarray:
    srgb = rgb.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92,
                      ((srgb + .055) / 1.055) ** 2.4)
    magnitude = np.sqrt(sum(
        cv2.Sobel(linear[:, :, channel], cv2.CV_32F, dx, dy, ksize=3) ** 2
        for channel in range(3) for dx, dy in ((1, 0), (0, 1))))
    scale = max(float(np.percentile(magnitude, 95)), 1e-6)
    return np.clip(magnitude / scale, 0, 1)


def contour_candidates(contour: np.ndarray, mask: np.ndarray,
                       max_shift: int) -> np.ndarray:
    points = contour[:, 0, :].astype(np.float32)
    height, width = mask.shape
    candidates = np.zeros((len(points), max_shift + 1, 2), dtype=np.int32)
    for index, point in enumerate(points):
        previous = points[(index - 2) % len(points)]
        following = points[(index + 2) % len(points)]
        tangent = following - previous
        norm = max(float(np.linalg.norm(tangent)), 1e-6)
        normal = np.array((-tangent[1], tangent[0])) / norm
        plus = np.rint(point + normal).astype(int)
        minus = np.rint(point - normal).astype(int)
        plus_inside = (0 <= plus[0] < width and 0 <= plus[1] < height and
                       mask[plus[1], plus[0]])
        minus_inside = (0 <= minus[0] < width and 0 <= minus[1] < height and
                        mask[minus[1], minus[0]])
        if minus_inside and not plus_inside:
            normal = -normal
        elif not plus_inside:
            normal[:] = 0
        last = np.rint(point).astype(int)
        for shift in range(max_shift + 1):
            candidate = np.rint(point + normal * shift).astype(int)
            if (0 <= candidate[0] < width and 0 <= candidate[1] < height and
                    mask[candidate[1], candidate[0]]):
                last = candidate
            candidates[index, shift] = last
    return candidates


def snapped_contour(contour: np.ndarray, mask: np.ndarray,
                    gradient: np.ndarray, max_shift: int) -> np.ndarray:
    candidates = contour_candidates(contour, mask, max_shift)
    count, states = candidates.shape[:2]
    if count < 5:
        return contour
    scores = np.full((count, states), -np.inf, dtype=np.float32)
    parents = np.zeros((count, states), dtype=np.int32)
    scores[0, 0] = 0
    for index in range(1, count):
        boundary = candidates[index, 0]
        baseline = gradient[boundary[1], boundary[0]]
        for shift in range(states):
            pixel = candidates[index, shift]
            strength = gradient[pixel[1], pixel[0]]
            if shift and (np.array_equal(pixel, boundary) or
                          strength < .38 or strength < baseline + .12):
                continue
            evidence = 0 if shift == 0 else strength - .35 - .1 * shift
            transitions = scores[index - 1] - .22 * np.abs(
                np.arange(states) - shift)
            parent = int(np.argmax(transitions))
            scores[index, shift] = transitions[parent] + evidence
            parents[index, shift] = parent
    state = int(np.argmax(scores[-1] - .22 * np.arange(states)))
    chosen = np.zeros(count, dtype=np.int32)
    chosen[-1] = state
    for index in range(count - 1, 0, -1):
        chosen[index - 1] = parents[index, chosen[index]]
    snapped = candidates[np.arange(count), chosen].astype(np.int32)
    return snapped[:, None, :]


def refine_regions(regions: np.ndarray, gradient: np.ndarray,
                   max_shift: int = 3) -> tuple[np.ndarray, np.ndarray, int]:
    result = np.zeros_like(regions)
    outline = np.zeros(regions.shape, dtype=np.uint8)
    shifted = 0
    for region_id in range(1, int(regions.max()) + 1):
        original = (regions == region_id).astype(np.uint8)
        contours, _ = cv2.findContours(original, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        snapped = snapped_contour(contour, original > 0, gradient, max_shift)
        shifted += int(np.count_nonzero(np.any(contour[:, 0] != snapped[:, 0], axis=1)))
        candidate = np.zeros(regions.shape, dtype=np.uint8)
        cv2.drawContours(candidate, [snapped], -1, 1, cv2.FILLED)
        core = ndimage.distance_transform_edt(original > 0) > max_shift
        selected = (original > 0) & ((candidate > 0) | core)
        if selected.sum() < .8 * original.sum():
            selected = original > 0
            snapped = contour
        result[selected & (result == 0)] = region_id
        cv2.drawContours(outline, [snapped], -1, 255, 1)
    return result, outline, shifted


def draw_panel(display: np.ndarray, b_raw: np.ndarray, b_outline: np.ndarray,
               b_fixed: np.ndarray, e_raw: np.ndarray, e_outline: np.ndarray,
               e_fixed: np.ndarray, scale: int) -> Image.Image:
    height, width = b_raw.shape
    b_edge_view = display.copy()
    e_edge_view = display.copy()
    b_edge_view[b_outline > 0] = (0, 255, 0)
    e_edge_view[e_outline > 0] = (0, 255, 0)
    panels = (Image.fromarray(display), overlay(display, b_raw, .45),
              Image.fromarray(b_edge_view), overlay(display, b_fixed, .45),
              overlay(display, e_raw, .45), Image.fromarray(e_edge_view),
              overlay(display, e_fixed, .45))
    titles = ("JPG", "B raw", "B outline", "B fixed", "E raw", "E outline", "E fixed")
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
    for index in tqdm(indices, desc="Preview B/E boundary snap", unit="image"):
        path = paths[index]
        with Image.open(path) as image:
            b_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.e_input / path.name) as image:
            e_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if b_rgb.shape != e_rgb.shape or display.shape != b_rgb.shape:
            raise ValueError(f"Input size mismatch: {path.name}")
        gradient = linear_rgb_gradient(e_rgb)
        panels = []
        for model, rgb, name in ((b_model, b_rgb, "B"), (e_model, e_rgb, "E")):
            features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None]
                                .float().to(device) / 255, "srgb")
            groups = infer_full_groups(model, features, args.chunk, .5)
            raw = clean_large_regions(groups, .1, 5)
            fixed, outline, moved = refine_regions(raw, gradient, args.max_shift)
            panels.extend((raw, outline, fixed))
            records.append({"sample": path.name, "model": name,
                            "regions": int(raw.max()), "moved_vertices": moved,
                            "raw_pixels": int((raw > 0).sum()),
                            "fixed_pixels": int((fixed > 0).sum())})
        draw_panel(display, *panels, args.scale).save(comparison / path.name)
    (args.output / "summary.json").write_text(json.dumps({
        "images": len(indices), "b": b_info, "e": e_info,
        "b_input": str(args.b_input.resolve()),
        "edge_and_e_input": str(args.e_input.resolve()),
        "base_cleanup": "Exp-B 5x5 opening, connected components >=10%",
        "edge": "linear RGB Sobel magnitude on bilateral input",
        "boundary": "closed outer contour of each predicted region",
        "max_inward_shift": args.max_shift,
        "fallback": "preserve original if contour correction removes over 20%",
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
                        default=ROOT / "results/v3_b_e_boundary_snap_preview")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--max-shift", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.chunk < 1 or args.scale < 1 or args.max_shift < 1:
        parser.error("Invalid preview settings")
    run(args)


if __name__ == "__main__":
    main()
