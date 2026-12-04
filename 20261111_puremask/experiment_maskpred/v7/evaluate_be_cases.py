"""Re-evaluate V6 B/E outputs for the two selected V3 images."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
V6 = ROOT.parent / "v6"
V5 = ROOT.parent / "v5"
sys.path.insert(0, str(V6))
sys.path.insert(0, str(V5 / "exp_b"))
sys.path.insert(0, str(V5 / "exp_C"))
sys.path.insert(0, str(V5 / "common"))

from compare_ab_v3 import clean_large_regions, infer_full_groups, pixel_uv
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation
from exp_e.model import ARCHITECTURE as E_ARCHITECTURE, RegionContextUVRelation


CASES = (
    "000086_IMG20251226160216",
    "000088_IMG20251226160221",
)


def load_model(path: Path, architecture: str, experiment: str,
               model_class, device: torch.device):
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu",
                            weights_only=False)
    if (checkpoint.get("architecture") != architecture or
            checkpoint.get("experiment") != experiment):
        raise ValueError(f"Unexpected {experiment} checkpoint: {path}")
    config = checkpoint["config"]
    if config.get("input_color_space") != "srgb":
        raise ValueError(f"Expected sRGB checkpoint: {path}")
    model = model_class(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    return model.to(device).eval(), {
        "checkpoint": str(path.resolve()),
        "epoch": checkpoint["epoch"],
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def evaluate_mask(mask_b: np.ndarray, mask_e: np.ndarray) -> dict:
    b = mask_b > 0
    e = mask_e > 0
    b_area = int(b.sum())
    e_area = int(e.sum())
    union = int(np.logical_or(b, e).sum())
    intersection = int(np.logical_and(b, e).sum())
    total = int(b.size)
    return {
        "pixels": total,
        "b_mask_pixels": b_area,
        "e_mask_pixels": e_area,
        "b_mask_percent": 100 * b_area / total,
        "e_mask_percent": 100 * e_area / total,
        "e_minus_b_area_percentage_points": 100 * (e_area - b_area) / total,
        "e_extra_pixels_over_b": int(np.logical_and(e, ~b).sum()),
        "b_only_pixels": int(np.logical_and(b, ~e).sum()),
        "intersection_over_union": intersection / union if union else 1.0,
        "e_extra_fraction_of_e": (e_area - intersection) / e_area if e_area else 0.0,
    }


def evaluate_regions(b_regions: np.ndarray, e_regions: np.ndarray) -> list[dict]:
    """Measure E-region growth against B's retained union and individual regions."""
    b_union = b_regions > 0
    rows = []
    for region_id in np.unique(e_regions):
        if region_id == 0:
            continue
        support = e_regions == region_id
        area = int(support.sum())
        novel = int(np.logical_and(support, ~b_union).sum())
        overlaps = [
            {"b_region_id": int(b_id),
             "overlap_pixels": int(np.logical_and(support, b_regions == b_id).sum())}
            for b_id in np.unique(b_regions) if b_id > 0
        ]
        overlaps = sorted((row for row in overlaps if row["overlap_pixels"]),
                          key=lambda row: -row["overlap_pixels"])
        rows.append({
            "e_region_id": int(region_id),
            "e_region_pixels": area,
            "new_pixels_vs_b_union": novel,
            "new_fraction_of_e_region": novel / area,
            "b_region_overlaps": overlaps,
        })
    return rows


def evaluate_additions(b_regions: np.ndarray, e_regions: np.ndarray) -> list[dict]:
    """Describe each 4-connected E-only component after both final cleanups."""
    connectivity = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    rows = []
    for e_id in np.unique(e_regions):
        if e_id == 0:
            continue
        labels, count = ndimage.label(
            (e_regions == e_id) & (b_regions == 0), structure=connectivity)
        for component in range(1, count + 1):
            support = labels == component
            adjacent = ndimage.binary_dilation(support, structure=connectivity)
            b_ids = np.unique(b_regions[adjacent & (b_regions > 0)])
            rows.append({
                "e_region_id": int(e_id),
                "new_pixels": int(support.sum()),
                "touching_b_region_ids": [int(i) for i in b_ids],
            })
    return sorted(rows, key=lambda row: -row["new_pixels"])


def render_case(display: np.ndarray, mask_b: np.ndarray, mask_e: np.ndarray,
                scale: int = 4) -> Image.Image:
    height, width = mask_b.shape
    colors = {"B": np.array([40, 150, 255], dtype=np.float32),
              "E": np.array([255, 110, 35], dtype=np.float32)}
    panels = [display.copy(), display.copy(), display.copy()]
    for panel, mask, color in zip(panels[1:], (mask_b, mask_e), colors.values()):
        panel[mask] = np.rint(.5 * panel[mask] + .5 * color).astype(np.uint8)
    difference = np.zeros((height, width, 3), dtype=np.uint8)
    difference[np.logical_and(mask_b, ~mask_e)] = colors["B"].astype(np.uint8)
    difference[np.logical_and(mask_e, ~mask_b)] = colors["E"].astype(np.uint8)
    difference[np.logical_and(mask_e, mask_b)] = 255
    panels.append(difference)
    canvas = Image.new("RGB", (4 * width * scale, (height + 18) * scale), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, panel) in enumerate(zip(
            ("JPG", "B mask", "E mask", "Difference: B only / E only / overlap"), panels)):
        draw.text((index * width * scale + 3, 3), title, fill="black")
        canvas.paste(Image.fromarray(panel).resize(
            (width * scale, height * scale), Image.Resampling.NEAREST),
            (index * width * scale, 18 * scale))
    return canvas


@torch.inference_mode()
def run(args) -> None:
    device = torch.device(args.device)
    b_model, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                                 ContextUVRelation, device)
    e_model, e_info = load_model(args.e_checkpoint, E_ARCHITECTURE, "exp-e",
                                 RegionContextUVRelation, device)

    raw_dir = args.data_dir / "v3/norm_srgb_v2"
    filtered_dir = args.data_dir / "v3/norm_srgb_v2_bilateral_filtered"
    display_dir = args.data_dir / "v3/jpg"
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}

    for stem in CASES:
        raw = read_rgb(raw_dir / f"{stem}.png")
        filtered = read_rgb(filtered_dir / f"{stem}.png")
        if raw.shape != filtered.shape:
            raise ValueError(f"B/E input shape mismatch for {stem}")

        b_input = torch.from_numpy(raw).permute(2, 0, 1)[None].float().to(device) / 255
        e_input = torch.from_numpy(filtered).permute(2, 0, 1)[None].float().to(device) / 255
        b_groups = infer_full_groups(b_model, pixel_uv(b_input, "srgb"),
                                     args.chunk, args.same_probability)
        e_groups = infer_full_groups(e_model, pixel_uv(e_input, "srgb"),
                                     args.chunk, args.same_probability)
        b_regions = clean_large_regions(b_groups, args.area_percent / 100,
                                        args.opening_size)
        e_regions = clean_large_regions(e_groups, args.area_percent / 100,
                                        args.opening_size)
        b_mask = b_regions > 0
        e_mask = e_regions > 0

        case_dir = args.output / stem
        case_dir.mkdir()
        Image.fromarray(b_regions.astype(np.uint16)).save(case_dir / "b_region_ids.png")
        Image.fromarray(e_regions.astype(np.uint16)).save(case_dir / "e_region_ids.png")
        Image.fromarray(b_mask.astype(np.uint8) * 255).save(case_dir / "b_mask.png")
        Image.fromarray(e_mask.astype(np.uint8) * 255).save(case_dir / "e_mask.png")
        diff = np.zeros(b_mask.shape, dtype=np.uint8)
        diff[b_mask] = 85
        diff[e_mask] = np.where(b_mask[e_mask], 255, 170)
        Image.fromarray(diff).save(case_dir / "mask_difference.png")
        display_path = display_dir / f"{stem}.jpg"
        if display_path.is_file():
            display = read_rgb(display_path)
            Image.fromarray(display).save(case_dir / "display.jpg")
            render_case(display, b_mask, e_mask).save(case_dir / "comparison.png")
        rows[stem] = {**evaluate_mask(b_mask, e_mask),
                      "e_regions": evaluate_regions(b_regions, e_regions),
                      "e_only_components": evaluate_additions(b_regions, e_regions)}

    result = {
        "reference_comparison": str((V6 / "results/v3_exp_b_raw_exp_e_filtered_5x5_area10").resolve()),
        "b_checkpoint": b_info,
        "e_checkpoint": e_info,
        "inference": "full-image average-link relation clustering",
        "same_probability": args.same_probability,
        "postprocess": {
            "minimum_component_percent": args.area_percent,
            "operation": ("per-group 4-connected components; "
                          f"{args.opening_size}x{args.opening_size} elliptical morphological opening; "
                          f"retain components >={args.area_percent:g}% of image"),
            "opening_size": args.opening_size,
        },
        "cases": rows,
        "caveat": "No ground-truth masks are available for these two real images; area and overlap compare model outputs, not accuracy.",
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-checkpoint", type=Path,
                        default=V6 / "exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt")
    parser.add_argument("--e-checkpoint", type=Path,
                        default=V6 / "exp_e/runs/exp-e-addv6-bilateral-exp-b/best.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent.parent / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/b_e_final_vis_5x5_area10_components")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=0.5)
    parser.add_argument("--area-percent", type=float, default=10.0)
    parser.add_argument("--opening-size", type=int, default=5)
    args = parser.parse_args()
    if (args.chunk < 1 or not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1):
        parser.error("Invalid inference or postprocess settings")
    run(args)


if __name__ == "__main__":
    main()
