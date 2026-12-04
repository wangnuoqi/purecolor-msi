"""Infer the V7 Exp-E learned gate on arbitrary paired RGB input folders."""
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
EXPERIMENT = V7.parent
PUREMASK = EXPERIMENT.parent
sys.path.insert(0, str(V7))
sys.path.insert(0, str(EXPERIMENT / "v5/common"))

from exp_e.model import ARCHITECTURE, FrozenGateRelation
from exp_a.preview import region_overlay
from uv_residual import pixel_uv
import importlib.util

_clean_spec = importlib.util.spec_from_file_location(
    "v5_exp_c_clean", EXPERIMENT / "v5/exp_C/model.py")
_clean_module = importlib.util.module_from_spec(_clean_spec)
_clean_spec.loader.exec_module(_clean_module)
clean_large_regions = _clean_module.clean_large_regions


def read_rgb(path: Path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def cluster_relations(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    count = len(probabilities)
    if count < 2:
        return np.ones(count, dtype=np.int32)
    distances = 1. - (probabilities + probabilities.T) * .5
    np.fill_diagonal(distances, 0.)
    tree = linkage(squareform(distances.clip(0, 1), checks=False), method="average")
    return fcluster(tree, t=1. - threshold,
                    criterion="distance").astype(np.int32)


def cluster_map(probabilities, threshold, shape):
    return cluster_relations(probabilities, threshold).reshape(shape)


@torch.inference_mode()
def infer_probabilities(model, raw_rgb, filtered_rgb, device, chunk):
    raw = torch.from_numpy(raw_rgb).permute(2, 0, 1)[None].float().to(device) / 255
    filtered = torch.from_numpy(filtered_rgb).permute(2, 0, 1)[None].float().to(device) / 255
    raw_uv = pixel_uv(raw, "srgb")
    filtered_uv = pixel_uv(filtered, "srgb")
    b_features = model.b_branch.embedding(raw_uv).flatten(2).transpose(1, 2)[0]
    c_features = model.c_branch.embedding(filtered_uv).flatten(2).transpose(1, 2)[0]
    count = b_features.shape[0]
    probabilities = np.empty((count, count), dtype=np.float32)
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        b_logits = model.b_branch.pair_logits(
            b_features[start:stop, None, :], b_features[None, :, :])
        c_logits = model.c_branch.pair_logits(
            c_features[start:stop, None, :], c_features[None, :, :])
        branch_logits = torch.stack((b_logits, c_logits), dim=-1)
        weights = model.gate(branch_logits).softmax(dim=-1)
        fused_logits = (weights * branch_logits).sum(dim=-1)
        probabilities[start:stop] = fused_logits.sigmoid().cpu().numpy()
    return probabilities


def comparison_image(display, regions, scale=3):
    height, width = regions.shape
    panels = (Image.fromarray(display), region_overlay(display, regions))
    panel_width, panel_height = width * scale, height * scale
    canvas = Image.new("RGB", (panel_width * 2, panel_height + 26), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), "Input", fill="black")
    draw.text((panel_width + 4, 5), "Exp-E learned gate", fill="black")
    for index, panel in enumerate(panels):
        resized = panel.resize((panel_width, panel_height), Image.Resampling.NEAREST)
        canvas.paste(resized, (index * panel_width, 26))
    return canvas


def run(args):
    paths = sorted(args.input.glob("*.png"))
    selected_samples = set(args.samples or [])
    if args.sample is not None:
        selected_samples.add(args.sample)
    if selected_samples:
        paths = [path for path in paths if path.stem in selected_samples]
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No matching PNG images in {args.input} for sample={args.sample}")
    filtered_paths = [args.filtered_input / path.name for path in paths]
    missing = [path for path in filtered_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])

    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu",
                            weights_only=False)
    if (checkpoint.get("architecture"), checkpoint.get("experiment")) != (
            ARCHITECTURE, "exp-e"):
        raise ValueError("Expected a V7 Exp-E checkpoint")
    config = checkpoint["config"]
    model = FrozenGateRelation(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    cv2.setNumThreads(1)

    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {args.output}. Pass --overwrite to replace it.")
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    input_output = args.output / "input_images"
    raw_region_output = args.output / "precleaned_region_ids"
    raw_comparison_output = args.output / "precleaned_comparison"
    mask_output = args.output / "fused_masks"
    comparison_output = args.output / "comparison"
    for folder in (input_output, raw_region_output, raw_comparison_output,
                   mask_output, comparison_output):
        folder.mkdir()

    rows = []

    def save_result(path, raw_rgb, groups):
        Image.fromarray(groups.astype(np.uint16)).save(
            raw_region_output / path.name)
        comparison_image(raw_rgb, groups, args.display_scale).save(
            raw_comparison_output / path.name)
        regions = clean_large_regions(
            groups, args.area_percent / 100, args.opening_size)
        mask = (regions > 0).astype(np.uint8) * 255
        shutil.copy2(path, input_output / path.name)
        Image.fromarray(mask).save(mask_output / path.name)
        comparison_image(raw_rgb, regions, args.display_scale).save(
            comparison_output / path.name)
        rows.append({
            "sample": path.stem,
            "image_pixels": int(mask.size),
            "selected_pixels": int(np.count_nonzero(mask)),
            "selected_fraction": float(np.mean(mask > 0)),
            "region_count": int(np.unique(regions[regions > 0]).size),
        })

    pending = deque()
    with ThreadPoolExecutor(max_workers=args.cluster_workers) as executor:
        for path, filtered_path in tqdm(
                zip(paths, filtered_paths), total=len(paths),
                desc="V7 Exp-E inference", unit="image"):
            raw_rgb = read_rgb(path)
            filtered_rgb = read_rgb(filtered_path)
            if raw_rgb.shape != filtered_rgb.shape:
                raise ValueError(f"Input sizes differ for {path.name}")
            probabilities = infer_probabilities(
                model, raw_rgb, filtered_rgb, device, args.chunk)
            future = executor.submit(
                cluster_map, probabilities, args.same_probability, raw_rgb.shape[:2])
            pending.append((path, raw_rgb, future))
            if len(pending) >= args.cluster_workers:
                ready_path, ready_rgb, ready_future = pending.popleft()
                save_result(ready_path, ready_rgb, ready_future.result())
        for path, raw_rgb, future in pending:
            save_result(path, raw_rgb, future.result())

    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "experiment": "exp-e",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "epoch": checkpoint["epoch"],
        "images": len(rows),
        "input": str(args.input.resolve()),
        "filtered_input": str(args.filtered_input.resolve()),
        "comparison_base": str(args.input.resolve()),
        "comparison_panels": ["Input", "Exp-E learned gate"],
        "precleaned_outputs": ["precleaned_region_ids", "precleaned_comparison"],
        "same_probability": args.same_probability,
        "opening_size": args.opening_size,
        "area_percent": args.area_percent,
        "postprocessing": {
            "clustering": "average-linkage on symmetrized pair probabilities",
            "opening_size": args.opening_size,
            "minimum_component_fraction": args.area_percent / 100,
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-e-frozen-learned-gat/best.pt")
    parser.add_argument("--input", type=Path,
                        default=PUREMASK / "data/v5/norm_srgb")
    parser.add_argument("--filtered-input", type=Path,
                        default=PUREMASK / "data/v5/norm_srgb_mean3x3_filtered")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v5_norm_srgb_mean3x3_exp_e")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cluster-workers", type=int, default=8)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--display-scale", type=int, default=3)
    parser.add_argument("--sample", help="Infer one input image by filename stem")
    parser.add_argument("--samples", nargs="+",
                        help="Infer selected input images by filename stem")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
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
