"""Run V8 Exp-A on norm_srgb PNGs and save branch and fused predictions."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import colorsys
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[2] / "data"
sys.path.insert(0, str(ROOT.parent))
from common.data import bilateral_filter_rgb, read_rgb
from common.model import ARCHITECTURE, FrozenGateRelation, pixel_uv


def validate_checkpoint_metadata(checkpoint):
    supported = (
        (ARCHITECTURE, "exp-a"),
        (ARCHITECTURE, "exp-b-gate"),
        (ARCHITECTURE, "exp-c-gate"),
        (ARCHITECTURE, "exp-d-gate"),
        ("v7_e_v6b_v7c_frozen_learned_gate_v1", "exp-e"),
    )
    if (checkpoint.get("architecture"), checkpoint.get("experiment")) not in supported:
        raise ValueError("Expected a V8 learned-gate or V7 Exp-E checkpoint")


def cluster_relations(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    count = len(probabilities)
    if count < 2:
        return np.ones(count, dtype=np.int32)
    distance = 1. - (probabilities + probabilities.T) * .5
    np.fill_diagonal(distance, 0.)
    tree = linkage(squareform(distance.clip(0, 1), checks=False), method="average")
    return fcluster(tree, t=1. - threshold,
                    criterion="distance").astype(np.int32)


@torch.inference_mode()
def infer_groups(model, raw_rgb, device, chunk, threshold, *,
                 bilateral_rgb=None, fused_only=False, cluster_executor=None):
    """Return the fused color groups and optionally the two branch group maps."""
    if bilateral_rgb is None:
        bilateral_rgb = bilateral_filter_rgb(raw_rgb)
    if raw_rgb.shape != bilateral_rgb.shape:
        raise ValueError("Raw and bilateral images must have matching dimensions")
    raw = torch.from_numpy(raw_rgb).permute(2, 0, 1)[None].float().to(device) / 255
    bilateral = torch.from_numpy(bilateral_rgb).permute(2, 0, 1)[None].float().to(device) / 255
    raw_uv = pixel_uv(raw, "srgb")
    bilateral_uv = pixel_uv(bilateral, "srgb")
    b_embedding = model.b_branch.embedding(raw_uv)
    c_embedding = model.c_branch.embedding(bilateral_uv)
    b_features = b_embedding.flatten(2).transpose(1, 2)[0]
    c_features = c_embedding.flatten(2).transpose(1, 2)[0]
    count = b_features.shape[0]
    outputs = ("fused",) if fused_only else ("b", "c", "fused")
    probabilities = {key: np.empty((count, count), dtype=np.float32)
                     for key in outputs}
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        b_logits = model.b_branch.pair_logits(
            b_features[start:stop, None, :], b_features[None, :, :])
        c_logits = model.c_branch.pair_logits(
            c_features[start:stop, None, :], c_features[None, :, :])
        branch_logits = torch.stack((b_logits, c_logits), dim=-1)
        gate_weights = model.gate(branch_logits).softmax(dim=-1)
        fused_logits = (gate_weights * branch_logits).sum(dim=-1)
        if not fused_only:
            probabilities["b"][start:stop] = b_logits.sigmoid().cpu().numpy()
            probabilities["c"][start:stop] = c_logits.sigmoid().cpu().numpy()
        probabilities["fused"][start:stop] = fused_logits.sigmoid().cpu().numpy()
    shape = raw_rgb.shape[:2]
    if cluster_executor is None:
        return cluster_maps(probabilities, threshold, shape)
    return cluster_executor.submit(cluster_maps, probabilities, threshold, shape)


def cluster_maps(probabilities, threshold, shape):
    return {key: cluster_relations(value, threshold).reshape(shape)
            for key, value in probabilities.items()}


def resolve_display_paths(input_paths, display_dir):
    """Match model PNGs to display JPGs by capture suffix after the numeric ID."""
    display_by_capture = {}
    for path in sorted(display_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        _, separator, capture = path.stem.partition("_")
        if not separator or capture in display_by_capture:
            raise ValueError(f"Display JPG names must have unique capture IDs: {path}")
        display_by_capture[capture] = path

    resolved = []
    for path in input_paths:
        _, separator, capture = path.stem.partition("_")
        if not separator or capture not in display_by_capture:
            raise FileNotFoundError(f"No matching display JPG for {path.name} in {display_dir}")
        resolved.append(display_by_capture[capture])
    return resolved


def clean_large_regions(groups: np.ndarray, min_fraction: float = .1,
                        kernel_size: int = 3, *,
                        opening_kernel: np.ndarray | None = None,
                        dilation_kernel: np.ndarray | None = None) -> np.ndarray:
    """Remove narrow bridges and protrusions from large connected color areas."""
    if kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError("kernel_size must be a positive odd number")
    result = np.zeros_like(groups, dtype=np.int32)
    kernel = opening_kernel
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    minimum = int(np.ceil(groups.size * min_fraction))
    next_id = 0
    for group in np.unique(groups):
        if group == 0:
            continue
        _, pieces = cv2.connectedComponents((groups == group).astype(np.uint8), connectivity=4)
        for piece in range(1, int(pieces.max()) + 1):
            mask = (pieces == piece).astype(np.uint8)
            if mask.sum() < minimum:
                continue
            if dilation_kernel is None:
                opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            else:
                eroded = cv2.erode(mask, kernel)
                opened = cv2.dilate(eroded, dilation_kernel)
            count, cleaned = cv2.connectedComponents(opened, connectivity=4)
            for component in range(1, count):
                support = cleaned == component
                if support.sum() >= minimum:
                    next_id += 1
                    result[support] = next_id
    return result


def region_overlay(display: np.ndarray, regions: np.ndarray):
    result = display.astype(np.float32).copy()
    for region_id in np.unique(regions):
        if region_id == 0:
            continue
        hue = ((int(region_id) - 1) * .61803398875 + .08) % 1
        color = np.asarray(colorsys.hsv_to_rgb(hue, .85, 1)) * 255
        selected = regions == region_id
        result[selected] = .55 * result[selected] + .45 * color
    return Image.fromarray(np.rint(result).clip(0, 255).astype(np.uint8))


def render_comparison(display, regions, scale=3, *, fused_only=False,
                      display_is_jpg=False):
    keys = ("fused",) if fused_only else ("b", "c", "fused")
    input_title = "Input JPG" if display_is_jpg else "Input image"
    if fused_only:
        titles = (input_title, "Learned gate")
    else:
        titles = (("Input JPG" if display_is_jpg else "Input image"),
                  "B regions", "C regions", "Learned gate")
    panels = [Image.fromarray(display)]
    panels.extend(region_overlay(display, regions[key]) for key in keys)
    height, width = display.shape[:2]
    panel_width, panel_height = width * scale, height * scale
    canvas = Image.new("RGB", (len(panels) * panel_width, panel_height + 26), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, panel) in enumerate(zip(titles, panels)):
        draw.text((index * panel_width + 4, 5), title, fill="black")
        resized = panel.resize((panel_width, panel_height), Image.Resampling.NEAREST)
        canvas.paste(resized, (index * panel_width, 26))
    return canvas


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    paths = sorted(args.input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNGs in {args.input}")
    pairs = [args.filtered_input / path.name for path in paths] if args.filtered_input else [None] * len(paths)
    for paired in pairs:
        if paired is not None and not paired.is_file():
            raise FileNotFoundError(paired)
    display_paths = (resolve_display_paths(paths, args.display_input)
                     if args.display_input else paths)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint_metadata(checkpoint)
    config = checkpoint["config"]
    device = torch.device(args.device)
    model = FrozenGateRelation(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    model.to(device).eval()
    cv2.setNumThreads(1)
    folders = ({"fused": "fused_region_ids"} if args.fused_only else
               {"b": "b_branch_region_ids", "c": "c_branch_region_ids",
                "fused": "fused_region_ids"})
    for folder in (*folders.values(), "fused_masks", "comparison"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample", "image_pixels",
                         *(f"{key}_pixels" for key in folders)))
        def save_result(path, display, groups):
            regions = {key: clean_large_regions(value, args.area_percent / 100, args.opening_size)
                       for key, value in groups.items()}
            for key, value in regions.items():
                Image.fromarray(value.astype(np.uint16)).save(args.output / folders[key] / path.name)
            Image.fromarray((regions["fused"] > 0).astype(np.uint8) * 255).save(
                args.output / "fused_masks" / path.name)
            render_comparison(
                display, regions, fused_only=args.fused_only,
                display_is_jpg=bool(args.display_input)).save(
                    args.output / "comparison" / path.name)
            writer.writerow((path.stem, display.shape[0] * display.shape[1],
                             *(int(np.count_nonzero(regions[key])) for key in folders)))

        pending = deque()
        with ThreadPoolExecutor(max_workers=args.cluster_workers) as executor:
            for path, paired, display_path in tqdm(
                    zip(paths, pairs, display_paths), total=len(paths), unit="image"):
                raw = read_rgb(path)
                display = read_rgb(display_path) if args.display_input else raw
                if display.shape != raw.shape:
                    raise ValueError(f"Display/model input dimensions differ for {path.name}")
                future = infer_groups(
                    model, raw, device, args.chunk, args.same_probability,
                    bilateral_rgb=read_rgb(paired) if paired is not None else None,
                    fused_only=args.fused_only,
                    cluster_executor=executor)
                pending.append((path, display, future))
                if len(pending) >= args.cluster_workers:
                    ready_path, ready_display, ready = pending.popleft()
                    save_result(ready_path, ready_display, ready.result())
            for path, display, future in pending:
                save_result(path, display, future.result())
    summary = {"images": len(paths), "checkpoint": str(args.checkpoint.resolve()),
               "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               "epoch": checkpoint["epoch"], "input": str(args.input.resolve()),
               "filtered_input": str(args.filtered_input.resolve()) if args.filtered_input else None,
               "display_input": str(args.display_input.resolve()) if args.display_input else None,
               "same_probability": args.same_probability, "opening_size": args.opening_size,
               "area_percent": args.area_percent,
               "fused_only": args.fused_only,
               "comparison_panels": (["Input image", "Learned gate"] if not args.display_input
                                     else ["Input JPG", "Learned gate"])
               if args.fused_only else None}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/exp-a/best.pt")
    parser.add_argument("--input", type=Path, default=DATA / "v5/norm_srgb")
    parser.add_argument("--filtered-input", type=Path)
    parser.add_argument("--display-input", type=Path,
                        help="Optional JPG folder used as the comparison and overlay base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cluster-workers", type=int, default=4)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=3)
    parser.add_argument("--fused-only", action="store_true",
                        help="Save only the input and final learned-gate result")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.chunk < 1 or args.cluster_workers < 1 or not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1 or args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
