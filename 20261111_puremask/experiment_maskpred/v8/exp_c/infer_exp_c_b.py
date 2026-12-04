"""Infer with the Exp-C B branch and save a two-panel mask comparison."""
from __future__ import annotations

import argparse
import colorsys
import csv
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import hashlib
import json
from pathlib import Path
import importlib.util
import shutil
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
V8_ROOT = ROOT.parent
DATA = ROOT.parents[2] / "data"
sys.path.insert(0, str(V8_ROOT))

from common.data import read_rgb
from common.model import ContextUVRelation, V6_B_ARCHITECTURE, pixel_uv

_clean_spec = importlib.util.spec_from_file_location(
    "v5_exp_c_clean", V8_ROOT.parent / "v5/exp_C/model.py")
_clean_module = importlib.util.module_from_spec(_clean_spec)
_clean_spec.loader.exec_module(_clean_module)
clean_large_regions = _clean_module.clean_large_regions


def validate_checkpoint(checkpoint):
    if (checkpoint.get("architecture"), checkpoint.get("experiment")) != (
            V6_B_ARCHITECTURE, "exp-c-b"):
        raise ValueError("Expected an Exp-C B-branch checkpoint")


def cluster_relations(probabilities, threshold):
    count = len(probabilities)
    if count < 2:
        return np.ones(count, dtype=np.int32)
    distance = 1. - (probabilities + probabilities.T) * .5
    np.fill_diagonal(distance, 0.)
    tree = linkage(squareform(distance.clip(0, 1), checks=False), method="average")
    return fcluster(tree, t=1. - threshold, criterion="distance").astype(np.int32)


@torch.inference_mode()
def infer_groups(model, rgb, device, chunk, threshold, *, cluster_executor=None):
    image = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
    uv = pixel_uv(image, "srgb")
    features = model.embedding(uv).flatten(2).transpose(1, 2)[0]
    count = features.shape[0]
    probabilities = np.empty((count, count), dtype=np.float32)
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        logits = model.pair_logits(features[start:stop, None, :], features[None, :, :])
        probabilities[start:stop] = logits.sigmoid().cpu().numpy()
    if cluster_executor is None:
        return cluster_relations(probabilities, threshold).reshape(rgb.shape[:2])
    return cluster_executor.submit(cluster_group_map, probabilities, threshold,
                                   rgb.shape[:2])


def cluster_group_map(probabilities, threshold, shape):
    return cluster_relations(probabilities, threshold).reshape(shape)


def comparison_image(rgb, regions, scale=3):
    height, width = regions.shape
    header = 24
    input_image = Image.fromarray(rgb)
    overlay = rgb.astype(np.float32).copy()
    for region_id in np.unique(regions):
        if region_id == 0:
            continue
        hue = ((int(region_id) - 1) * .61803398875 + .08) % 1
        color = np.asarray(colorsys.hsv_to_rgb(hue, .85, 1.)) * 255
        selected = regions == region_id
        overlay[selected] = .55 * overlay[selected] + .45 * color
    overlay_image = Image.fromarray(np.rint(overlay).clip(0, 255).astype(np.uint8))
    input_image = input_image.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    overlay_image = overlay_image.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (width * scale * 2, height * scale + header), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), "Input", fill="black")
    draw.text((width * scale + 4, 5), "Exp-C B clustered regions", fill="black")
    canvas.paste(input_image, (0, header))
    canvas.paste(overlay_image, (width * scale, header))
    return canvas


def prepare_output_directory(output, overwrite=False):
    output = Path(output)
    if output.exists():
        if not overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)


def run(args):
    prepare_output_directory(args.output, overwrite=args.overwrite)
    paths = sorted(args.input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNG images in {args.input}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint(checkpoint)
    config = checkpoint["config"]
    model = ContextUVRelation(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    cv2.setNumThreads(1)

    folders = {"regions": args.output / "region_ids",
               "masks": args.output / "masks",
               "comparison": args.output / "comparison"}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    rows = []

    def save_result(path, rgb, groups):
        regions = clean_large_regions(groups, args.area_percent / 100, args.opening_size)
        mask = regions > 0
        Image.fromarray(regions.astype(np.uint16)).save(folders["regions"] / path.name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folders["masks"] / path.name)
        comparison_image(rgb, regions, args.display_scale).save(
            folders["comparison"] / path.name)
        rows.append({"sample": path.stem, "image_pixels": mask.size,
                     "selected_pixels": int(mask.sum()),
                     "selected_fraction": float(mask.mean())})

    pending = deque()
    with ThreadPoolExecutor(max_workers=args.cluster_workers) as executor:
        for path in tqdm(paths, desc="Exp-C B inference", unit="image"):
            rgb = read_rgb(path)
            future = infer_groups(model, rgb, device, args.chunk,
                                  args.same_probability,
                                  cluster_executor=executor)
            pending.append((path, rgb, future))
            if len(pending) >= args.cluster_workers:
                ready_path, ready_rgb, ready = pending.popleft()
                save_result(ready_path, ready_rgb, ready.result())
        for path, rgb, future in pending:
            save_result(path, rgb, future.result())

    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "experiment": "exp-c-b",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "epoch": checkpoint["epoch"],
        "input": str(args.input.resolve()),
        "images": len(paths),
        "same_probability": args.same_probability,
        "area_percent": args.area_percent,
        "opening_size": args.opening_size,
        "comparison_panels": ["Input", "Exp-C B clustered regions"],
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
                        default=ROOT / "runs/exp-c-b-center3x3/best.pt")
    parser.add_argument("--input", type=Path,
                        default=DATA / "v5/grayworld_norm_srgb")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cluster-workers", type=int, default=8)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--display-scale", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the existing output directory before inference")
    args = parser.parse_args()
    if (args.chunk < 1 or args.cluster_workers < 1 or args.display_scale < 1 or
            not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
