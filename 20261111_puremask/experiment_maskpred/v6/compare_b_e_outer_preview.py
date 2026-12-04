"""Compare V6-B, filtered Exp-E, and B with filtered-input Otsu contours."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from compare_ab_v3 import load_model
from compare_v5d_v6bc_v3 import overlay
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation
from exp_e.infer_exp_e import largest_outer_contours, select_large_components
from exp_e.regions import gray_otsu_edges
from compare_ab_v3 import clean_large_regions, infer_full_groups, pixel_uv


ROOT = Path(__file__).resolve().parent


def panel(display: np.ndarray, maps: list[np.ndarray], edge: np.ndarray,
          scale: int) -> Image.Image:
    height, width = display.shape[:2]
    titles = ("JPG", "V6-B", "E raw", "B outer", "E outer", "Otsu")
    canvas = Image.new("RGB", (len(titles) * width, height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(titles):
        draw.text((index * width + 2, 4), title, fill="black")
    canvas.paste(Image.fromarray(display), (0, 22))
    for index, regions in enumerate(maps, 1):
        canvas.paste(overlay(display, regions, .45), (index * width, 22))
    edge_display = display.copy()
    edge_display[edge > 0] = (0, 255, 255)
    canvas.paste(Image.fromarray(edge_display), ((len(titles) - 1) * width, 22))
    if scale > 1:
        canvas = canvas.resize((canvas.width * scale, canvas.height * scale),
                               Image.Resampling.NEAREST)
    return canvas


@torch.inference_mode()
def run(args):
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}")
    device = torch.device(args.device)
    model, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                               ContextUVRelation, device)
    paths = sorted((args.e_source / "color_group_ids").glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No Exp-E color groups in {args.e_source}")
    e_summary = json.loads((args.e_source / "summary.json").read_text())
    filtered_input = Path(e_summary["input"])
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True, exist_ok=args.overwrite)
    for path in paths:
        with Image.open(args.b_input / path.name) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(filtered_input / path.name) as image:
            filtered_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(path) as image:
            e_groups = np.asarray(image, dtype=np.int32).copy()
        with Image.open(args.e_source / "region_ids" / path.name) as image:
            otsu_regions = np.asarray(image, dtype=np.int32).copy()
        if (display.shape != rgb.shape or filtered_rgb.shape != rgb.shape or
                e_groups.shape != rgb.shape[:2] or otsu_regions.shape != e_groups.shape):
            raise ValueError(f"Input size mismatch: {path.name}")
        features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None]
                            .float().to(device) / 255, "srgb")
        b_groups = infer_full_groups(model, features, args.chunk, args.same_probability)
        b_result = clean_large_regions(b_groups, .1, 3)
        e_result = select_large_components(e_groups, .1, 3)
        b_outer = largest_outer_contours(b_groups, otsu_regions)
        b_outer_result = select_large_components(b_outer, .1, 3)
        e_outer = largest_outer_contours(e_groups, otsu_regions)
        e_outer_result = select_large_components(e_outer, .1, 3)
        edge, _ = gray_otsu_edges(filtered_rgb)
        panel(display, [b_result, e_result, b_outer_result, e_outer_result],
              edge, args.scale).save(comparison / path.name)
    metadata = {"images": len(paths), "b": b_info,
                "b_input": str(args.b_input.resolve()),
                "e_source": str(args.e_source.resolve()),
                "filtered_input": str(filtered_input.resolve()),
                "display": str(args.display_dir.resolve()),
                "otsu": "saved grayscale Otsu regions from filtered Exp-E input",
                "opening_size": 3, "area_percent": 10,
                "b_outer": "largest filled Otsu-intersection outer contour per B color group",
                "e_outer": "largest filled Otsu-intersection outer contour per E color group",
                "edge_display": "binary grayscale Sobel-Otsu edge from filtered input, cyan on JPG",
                "scale": args.scale}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-checkpoint", type=Path,
                        default=ROOT / "exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt")
    parser.add_argument("--b-input", type=Path,
                        default=ROOT / "../../data/v3/norm_srgb_v2")
    parser.add_argument("--e-source", type=Path,
                        default=ROOT / "results/v3_bilateral_exp_e_group_first_area10_opening3")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_b_e_outer_preview")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.chunk < 1 or args.scale < 1 or args.limit is not None and args.limit < 1:
        parser.error("Invalid chunk, scale, or limit")
    run(args)


if __name__ == "__main__":
    main()
