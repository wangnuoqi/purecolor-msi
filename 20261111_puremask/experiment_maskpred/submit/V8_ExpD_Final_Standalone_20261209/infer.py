"""Run the V8 Exp-D learned gate on paired RGB PNGs and render JPG overlays."""

import argparse
import csv
import colorsys
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import fcluster, linkage

from model import FrozenGateRelation, srgb_to_uv


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def find_display_image(model_path, display_dir):
    candidates = sorted(
        path for path in display_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    exact = [path for path in candidates if path.stem == model_path.stem]
    if exact:
        return exact[0]

    _, separator, capture_id = model_path.stem.partition("_")
    if separator:
        matches = []
        for path in candidates:
            _, image_separator, image_capture = path.stem.partition("_")
            if image_separator and image_capture == capture_id:
                matches.append(path)
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError(f"No matching display image for {model_path.name} in {display_dir}")


@torch.inference_mode()
def predict_condensed(model, raw_rgb, filtered_rgb, device, chunk_size):
    if raw_rgb.shape != filtered_rgb.shape:
        raise ValueError("Raw and filtered images must have matching dimensions")
    if raw_rgb.ndim != 3 or raw_rgb.shape[2] != 3:
        raise ValueError("Input images must be RGB")

    raw = torch.from_numpy(np.array(raw_rgb, copy=True))
    raw = raw.permute(2, 0, 1)[None].float().to(device) / 255
    filtered = torch.from_numpy(np.array(filtered_rgb, copy=True))
    filtered = filtered.permute(2, 0, 1)[None].float().to(device) / 255
    raw_uv = srgb_to_uv(raw)
    filtered_uv = srgb_to_uv(filtered)

    b_features = model.b_branch.embedding(raw_uv).flatten(2).transpose(1, 2)[0]
    c_features = model.c_branch.embedding(filtered_uv).flatten(2).transpose(1, 2)[0]
    pixel_count = b_features.shape[0]
    distances = np.empty(pixel_count * (pixel_count - 1) // 2, dtype=np.float32)

    for row_start in range(0, pixel_count, chunk_size):
        row_stop = min(row_start + chunk_size, pixel_count)
        for col_start in range(row_start, pixel_count, chunk_size):
            col_stop = min(col_start + chunk_size, pixel_count)
            b_logits = model.b_branch.pair_logits(
                b_features[row_start:row_stop, None, :],
                b_features[None, col_start:col_stop, :],
            )
            c_logits = model.c_branch.pair_logits(
                c_features[row_start:row_stop, None, :],
                c_features[None, col_start:col_stop, :],
            )
            branch_logits = torch.stack((b_logits, c_logits), dim=-1)
            gate_weights = model.gate(branch_logits).softmax(dim=-1)
            same = (gate_weights * branch_logits).sum(dim=-1).sigmoid().cpu().numpy()

            if row_start == col_start:
                rows, cols = np.triu_indices(row_stop - row_start, k=1)
                rows += row_start
                cols += col_start
                same = same[np.triu_indices(row_stop - row_start, k=1)]
            else:
                rows = np.broadcast_to(
                    np.arange(row_start, row_stop)[:, None], same.shape
                ).reshape(-1)
                cols = np.broadcast_to(
                    np.arange(col_start, col_stop)[None, :], same.shape
                ).reshape(-1)
                same = same.reshape(-1)

            indices = pixel_count * rows - rows * (rows + 1) // 2 + cols - rows - 1
            distances[indices] = 1.0 - same
    return distances


def cluster_condensed(distances, pixel_count, same_probability):
    if pixel_count < 2:
        return np.ones(pixel_count, dtype=np.int32)
    tree = linkage(np.clip(distances, 0.0, 1.0), method="average")
    return fcluster(
        tree, t=1.0 - same_probability, criterion="distance"
    ).astype(np.int32)


def filter_regions(groups, min_area_fraction, opening_size):
    height, width = groups.shape
    minimum_area = int(np.ceil(height * width * min_area_fraction))
    result = np.zeros_like(groups, dtype=np.int32)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (opening_size, opening_size)
    )
    next_region_id = 0

    for group_id in np.unique(groups):
        if group_id == 0:
            continue
        _, pieces = cv2.connectedComponents(
            (groups == group_id).astype(np.uint8), connectivity=4
        )
        for piece_id in range(1, int(pieces.max()) + 1):
            piece = (pieces == piece_id).astype(np.uint8)
            if int(piece.sum()) < minimum_area:
                continue
            opened = cv2.morphologyEx(piece, cv2.MORPH_OPEN, kernel)
            count, components = cv2.connectedComponents(opened, connectivity=4)
            for component_id in range(1, count):
                selected = components == component_id
                if int(selected.sum()) >= minimum_area:
                    next_region_id += 1
                    result[selected] = next_region_id
    return result


def render_overlay(display_rgb, regions):
    overlay = display_rgb.astype(np.float32).copy()
    for region_id in np.unique(regions):
        if region_id == 0:
            continue
        hue = ((int(region_id) - 1) * 0.61803398875 + 0.08) % 1.0
        color = np.asarray(colorsys.hsv_to_rgb(hue, 0.85, 1.0), dtype=np.float32) * 255
        selected = regions == region_id
        overlay[selected] = 0.55 * overlay[selected] + 0.45 * color
    return np.rint(overlay).clip(0, 255).astype(np.uint8)


def render_comparison(display_rgb, regions, scale):
    height, width = regions.shape
    panel_size = (width * scale, height * scale)
    input_panel = Image.fromarray(display_rgb).resize(
        panel_size, Image.Resampling.NEAREST
    )
    overlay_panel = Image.fromarray(render_overlay(display_rgb, regions)).resize(
        panel_size, Image.Resampling.NEAREST
    )
    canvas = Image.new("RGB", (panel_size[0] * 2, panel_size[1] + 26), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), "Input JPG", fill="black")
    draw.text((panel_size[0] + 4, 5), "Exp-D learned gate | JPG", fill="black")
    canvas.paste(input_panel, (0, 26))
    canvas.paste(overlay_panel, (panel_size[0], 26))
    return canvas


def run(args):
    checkpoint_path = args.checkpoint
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected_architecture = "v8_a_v6b_v7c_frozen_learned_gate_v1"
    if checkpoint.get("architecture") != expected_architecture:
        raise ValueError(f"Expected checkpoint architecture {expected_architecture}")
    if checkpoint.get("experiment") != "exp-d-gate":
        raise ValueError("Expected a V8 Exp-D learned-gate checkpoint")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model = FrozenGateRelation(
        checkpoint["config"]["embedding_dim"], checkpoint["config"]["hidden"]
    )
    model.load_checkpoint(checkpoint)
    model.to(device).eval()

    paths = sorted(args.input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNG images found in {args.input}")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    output_folders = {
        "input_images": args.output / "input_images",
        "fused_masks": args.output / "fused_masks",
        "comparison": args.output / "comparison",
    }
    args.output.mkdir(parents=True)
    for folder in output_folders.values():
        folder.mkdir()

    rows = []
    for index, model_path in enumerate(paths, start=1):
        filtered_path = args.filtered_input / model_path.name
        if not filtered_path.is_file():
            raise FileNotFoundError(filtered_path)
        display_path = find_display_image(model_path, args.display_input)
        raw_rgb = read_rgb(model_path)
        filtered_rgb = read_rgb(filtered_path)
        display_rgb = read_rgb(display_path)
        if raw_rgb.shape != display_rgb.shape:
            raise ValueError(f"Model and display dimensions differ for {model_path.name}")

        distances = predict_condensed(
            model, raw_rgb, filtered_rgb, device, args.chunk_size
        )
        groups = cluster_condensed(
            distances, raw_rgb.shape[0] * raw_rgb.shape[1], args.same_probability
        ).reshape(raw_rgb.shape[:2])
        regions = filter_regions(groups, args.area_percent / 100.0, args.opening_size)
        mask = (regions > 0).astype(np.uint8) * 255
        Image.fromarray(mask).save(output_folders["fused_masks"] / f"{model_path.stem}.png")
        Image.fromarray(render_overlay(display_rgb, regions)).save(
            args.output / "comparison" / f"{model_path.stem}_overlay.png"
        )
        render_comparison(display_rgb, regions, args.display_scale).save(
            args.output / "comparison" / f"{model_path.stem}.png"
        )
        shutil.copy2(display_path, output_folders["input_images"] / display_path.name)
        selected_pixels = int(np.count_nonzero(mask))
        rows.append({
            "sample": model_path.stem,
            "image_pixels": int(mask.size),
            "selected_pixels": selected_pixels,
            "selected_fraction": selected_pixels / max(1, mask.size),
            "region_count": int(np.unique(regions[regions > 0]).size),
        })
        print(f"Processed {index}/{len(paths)}: {model_path.name}", flush=True)

    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "experiment": "exp-d-gate",
        "architecture": expected_architecture,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "images": len(rows),
        "input": str(args.input.resolve()),
        "filtered_input": str(args.filtered_input.resolve()),
        "display_input": str(args.display_input.resolve()),
        "same_probability": args.same_probability,
        "linkage": "average",
        "opening_size": args.opening_size,
        "area_percent": args.area_percent,
        "output": str(args.output.resolve()),
        "device": str(device),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=here / "checkpoint_best.pt")
    parser.add_argument("--input", type=Path, required=True,
                        help="Directory of 48 x 64 norm-sRGB model-input PNGs")
    parser.add_argument("--filtered-input", type=Path, required=True,
                        help="Directory of paired 48 x 64 3 x 3 mean-filtered PNGs")
    parser.add_argument("--display-input", type=Path, required=True,
                        help="Directory of matching JPG display images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=0.5)
    parser.add_argument("--area-percent", type=float, default=10.0)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--display-scale", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.display_scale < 1:
        parser.error("chunk-size and display-scale must be positive")
    if not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100:
        parser.error("same-probability and area-percent are out of range")
    if args.opening_size < 1 or args.opening_size % 2 != 1:
        parser.error("opening-size must be a positive odd number")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
