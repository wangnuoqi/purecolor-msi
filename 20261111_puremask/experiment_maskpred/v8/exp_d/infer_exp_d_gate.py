"""Infer the Exp-D learned gate and render V7-style two-panel comparisons."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
V8_ROOT = ROOT.parent
DATA = ROOT.parents[2] / "data"
sys.path.insert(0, str(V8_ROOT))

from common.model import ARCHITECTURE, FrozenGateRelation
from common.data import read_rgb
from exp_a.infer_exp_a import clean_large_regions, infer_groups, region_overlay


def validate_checkpoint(checkpoint):
    if (checkpoint.get("architecture"), checkpoint.get("experiment")) != (
            ARCHITECTURE, "exp-d-gate"):
        raise ValueError("Expected a V8 Exp-D learned-gate checkpoint")


def resolve_display_paths(input_paths, display_dir):
    """Match display images by capture suffix, accepting JPG or PNG inputs."""
    display_by_capture = {}
    display_by_stem = {}
    for path in sorted(display_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        display_by_stem[path.stem] = path
        _, separator, capture = path.stem.partition("_")
        if separator:
            if capture in display_by_capture:
                raise ValueError(f"Display capture IDs must be unique: {path}")
            display_by_capture[capture] = path

    resolved = []
    for path in input_paths:
        if path.stem in display_by_stem:
            resolved.append(display_by_stem[path.stem])
            continue
        _, separator, capture = path.stem.partition("_")
        if not separator or capture not in display_by_capture:
            raise FileNotFoundError(f"No matching display image for {path.name} in {display_dir}")
        resolved.append(display_by_capture[capture])
    return resolved


def comparison_image(display_rgb: np.ndarray, regions: np.ndarray, scale: int = 3):
    height, width = regions.shape
    input_panel = Image.fromarray(display_rgb)
    overlay_panel = region_overlay(display_rgb, regions)
    panel_size = (width * scale, height * scale)
    input_panel = input_panel.resize(panel_size, Image.Resampling.NEAREST)
    overlay_panel = overlay_panel.resize(panel_size, Image.Resampling.NEAREST)
    header = 26
    canvas = Image.new("RGB", (panel_size[0] * 2, panel_size[1] + header), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), "Input JPG", fill="black")
    draw.text((panel_size[0] + 4, 5), "Exp-D learned gate | JPG", fill="black")
    canvas.paste(input_panel, (0, header))
    canvas.paste(overlay_panel, (panel_size[0], header))
    return canvas


def prepare_output_directory(output: Path, overwrite: bool):
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output}. Pass --overwrite to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)


def run(args):
    paths = sorted(args.input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNG images in {args.input}")

    filtered_paths = [args.filtered_input / path.name for path in paths]
    missing = [path for path in filtered_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    display_paths = resolve_display_paths(paths, args.display_input)

    # Atomic checkpoint replacement means this snapshot is a complete best.pt
    # even while DDP training continues to save later epochs.
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu",
                            weights_only=False)
    validate_checkpoint(checkpoint)
    config = checkpoint["config"]
    model = FrozenGateRelation(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    cv2.setNumThreads(1)

    prepare_output_directory(args.output, args.overwrite)
    input_output = args.output / "input_images"
    mask_output = args.output / "fused_masks"
    comparison_output = args.output / "comparison"
    for folder in (input_output, mask_output, comparison_output):
        folder.mkdir()

    rows = []

    def save_result(path, display_path, display_rgb, groups):
        regions = clean_large_regions(
            groups["fused"], args.area_percent / 100, args.opening_size)
        mask = (regions > 0).astype(np.uint8) * 255
        shutil.copy2(display_path, input_output / display_path.name)
        Image.fromarray(mask).save(mask_output / f"{path.stem}.png")
        comparison_image(display_rgb, regions, args.display_scale).save(
            comparison_output / f"{path.stem}.png")
        rows.append({
            "sample": path.stem,
            "image_pixels": int(mask.size),
            "selected_pixels": int(np.count_nonzero(mask)),
            "selected_fraction": float(np.mean(mask > 0)),
            "region_count": int(np.unique(regions[regions > 0]).size),
        })

    pending = deque()
    with ThreadPoolExecutor(max_workers=args.cluster_workers) as executor:
        for path, filtered_path, display_path in tqdm(
                zip(paths, filtered_paths, display_paths),
                total=len(paths), desc="V8 Exp-D gate inference", unit="image"):
            raw_rgb = read_rgb(path)
            filtered_rgb = read_rgb(filtered_path)
            display_rgb = read_rgb(display_path)
            if raw_rgb.shape != filtered_rgb.shape or raw_rgb.shape != display_rgb.shape:
                raise ValueError(f"Input, filtered, and JPG sizes differ for {path.name}")
            future = infer_groups(
                model, raw_rgb, device, args.chunk, args.same_probability,
                bilateral_rgb=filtered_rgb, fused_only=True,
                cluster_executor=executor)
            pending.append((path, display_path, display_rgb, future))
            if len(pending) >= args.cluster_workers:
                ready_path, ready_display, ready_rgb, ready = pending.popleft()
                save_result(ready_path, ready_display, ready_rgb, ready.result())
        for path, display_path, display_rgb, future in pending:
            save_result(path, display_path, display_rgb, future.result())

    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "experiment": "exp-d-gate",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "epoch": checkpoint["epoch"],
        "images": len(rows),
        "input": str(args.input.resolve()),
        "filtered_input": str(args.filtered_input.resolve()),
        "display_input": str(args.display_input.resolve()),
        "comparison_panels": [
            "Input JPG" if all(path.suffix.lower() in (".jpg", ".jpeg")
                               for path in display_paths) else "Input image",
            "Exp-D learned gate overlay",
        ],
        "same_probability": args.same_probability,
        "opening_size": args.opening_size,
        "area_percent": args.area_percent,
        "postprocessing": {
            "clustering": "average-linkage on symmetrized pair probabilities",
            "same_probability_threshold": args.same_probability,
            "opening_size": args.opening_size,
            "minimum_component_fraction": args.area_percent / 100,
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-d-gate-center3x3/best.pt")
    parser.add_argument("--input", type=Path, default=DATA / "v3/norm_srgb_v2")
    parser.add_argument("--filtered-input", type=Path,
                        default=DATA / "v3/norm_srgb_v2_bilateral_filtered")
    parser.add_argument("--display-input", type=Path, default=DATA / "v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_norm_srgb_v2_expd_gate")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cluster-workers", type=int, default=8)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--display-scale", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace this output directory before inference")
    args = parser.parse_args()
    if (args.chunk < 1 or args.cluster_workers < 1 or args.display_scale < 1 or
            not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
