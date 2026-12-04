"""Infer Input, V6 B, V6 B + V7 C, and V7 E learned gate on paired V4 PNGs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from compare_input_v6b_v7d_v7e import load_checkpoint
from compare_v6_v7 import C_ARCHITECTURE, CModel
from exp_d.model import V6_B_ARCHITECTURE
from exp_a.preview import fuse_regions, fusion_display_regions, read_rgb, region_overlay
from exp_e.infer_exp_e import clean_large_regions, infer_groups
from exp_e.model import ARCHITECTURE as E_ARCHITECTURE, FrozenGateRelation
from infer_exp_b_full import infer_full_groups
from uv_residual import pixel_uv

ROOT = Path(__file__).resolve().parent


def render(raw, b, fused_colors, gate, two_panel=False):
    height, width = raw.shape[:2]
    panel_size = (3 * width, 3 * height)
    if two_panel:
        panels = (Image.fromarray(raw), region_overlay(raw, gate))
        titles = ("Input", "V7 E | learned gate")
    else:
        panels = (Image.fromarray(raw), *(region_overlay(raw, labels)
                                          for labels in (b, fused_colors, gate)))
        titles = ("Input", "V6 B", "V6 B + V7 C", "V7 E | learned gate")
    canvas = Image.new("RGB", (len(panels) * panel_size[0], 26 + panel_size[1]), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, panel) in enumerate(zip(titles, panels)):
        x = i * panel_size[0]
        draw.text((x + 4, 5), title, fill="black")
        canvas.paste(panel.resize(panel_size, Image.Resampling.NEAREST), (x, 26))
    return canvas


@torch.inference_mode()
def infer_branch(model, rgb, device, chunk):
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
    return clean_large_regions(infer_full_groups(model, pixel_uv(tensor, "srgb"), chunk, .5),
                               .10, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent.parent / "data/v4")
    parser.add_argument("--output", type=Path, default=ROOT / "results/v4_four_panel")
    parser.add_argument("--workers", type=int, default=8, help="Total CPU threads across ranks")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--two-panel", action="store_true",
                        help="Render only the input and learned-gate panels")
    opening = parser.add_mutually_exclusive_group()
    opening.add_argument("--gate-disk", type=int, nargs="?", const=5, choices=(3, 5, 7),
                         metavar="SIZE",
                         help="Use a 3x3, 5x5, or 7x7 disk for the learned-gate opening (5 if omitted)")
    opening.add_argument("--gate-ellipse", type=int, choices=(3, 5, 7),
                         metavar="SIZE", help="Use an OpenCV ellipse for the learned-gate opening (default: 5)")
    parser.add_argument("--gate-dilate-ellipse", type=int, choices=(3, 5, 7),
                        metavar="SIZE",
                        help="Use a separate ellipse for dilation after --gate-ellipse erosion")
    args = parser.parse_args()
    if args.gate_dilate_ellipse is not None and args.gate_ellipse is None:
        parser.error("--gate-dilate-ellipse requires --gate-ellipse")
    dilation_kernel = None
    if args.gate_dilate_ellipse is not None:
        size = args.gate_dilate_ellipse
        dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    gate_kernel = None
    if args.gate_disk is not None:
        radius = args.gate_disk // 2
        y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        gate_kernel = (x * x + y * y <= radius ** 2).astype(np.uint8)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.workers < world or args.chunk < 1:
        parser.error("--workers must be at least the rank count and --chunk must be positive")
    threads, extra = divmod(args.workers, world)
    torch.set_num_threads(threads + int(rank < extra))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)

    raw_dir = args.data / "norm_srgb"
    bilateral_dir = args.data / "norm_srgb_bilateral_filtered"
    names = {path.name for path in raw_dir.glob("*.png")}
    if not names or names != {path.name for path in bilateral_dir.glob("*.png")}:
        raise ValueError("V4 raw and bilateral PNG filenames must match")

    e_model, _ = load_checkpoint(
        ROOT / "exp_e/runs/exp-e-frozen-learned-gat/best.pt",
        E_ARCHITECTURE, "exp-e", FrozenGateRelation, device)
    b_model, _ = load_checkpoint(
        ROOT.parent / "v6/exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt",
        V6_B_ARCHITECTURE, "exp-b", type(e_model.b_branch), device)
    c_model, _ = load_checkpoint(
        ROOT / "exp_c/runs/exp-c-1x1-bilateral-workers8/best.pt",
        C_ARCHITECTURE, "exp-c", CModel, device)

    args.output.mkdir(parents=True, exist_ok=True)
    assigned = sorted(names)[rank::world]
    print(f"Rank {rank}/{world} on {device}: {len(assigned)} images", flush=True)
    for index, name in enumerate(assigned, 1):
        raw, bilateral = read_rgb(raw_dir / name), read_rgb(bilateral_dir / name)
        if raw.shape != bilateral.shape:
            raise ValueError(f"V4 input dimensions differ: {name}")
        b = c = colors = None
        if not args.two_panel:
            b = infer_branch(b_model, raw, device, args.chunk)
            c = infer_branch(c_model, bilateral, device, args.chunk)
            fused, _ = fuse_regions(b, c, open_additions=True)
            colors = fusion_display_regions(b, c, fused, new_color_above_source_fraction=.10)
        gate = clean_large_regions(
            infer_groups(e_model, raw, bilateral, device, args.chunk, .5,
                         fused_only=True)["fused"],
            .10, args.gate_ellipse or 5, opening_kernel=gate_kernel,
            dilation_kernel=dilation_kernel)
        temporary = args.output / f"{name}.tmp"
        render(raw, b, colors, gate, two_panel=args.two_panel).save(temporary, format="PNG")
        temporary.replace(args.output / name)
        if index % 25 == 0 or index == len(assigned):
            print(f"Rank {rank}: {index}/{len(assigned)}", flush=True)


if __name__ == "__main__":
    main()
