"""Infer pixel color groups and refine them with grayscale-Otsu regions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import fcluster, linkage
from scipy import ndimage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
V6 = ROOT.parent
sys.path.insert(0, str(V6))
sys.path.insert(0, str(V6.parent / "v5" / "common"))

from exp_e.model import ARCHITECTURE, RegionContextUVRelation
from exp_e.regions import gray_otsu_regions
from uv_residual import pixel_uv


def complete_link_groups(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Cluster only when every cross-cluster pair meets the similarity threshold."""
    count = len(probabilities)
    if count <= 1:
        return np.ones(count, dtype=np.int32)
    distances = 1.0 - (probabilities + probabilities.T) * .5
    distances = distances.clip(0, 1)
    np.fill_diagonal(distances, 0)
    tree = linkage(squareform(distances, checks=False), method="complete")
    return fcluster(tree, t=1.0 - threshold, criterion="distance").astype(np.int32)


def load_model(checkpoint_path: Path, device: torch.device):
    payload = checkpoint_path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("experiment") != "exp-e":
        raise ValueError("Expected an Exp-E checkpoint")
    config = checkpoint["config"]
    model = RegionContextUVRelation(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    return model.to(device).eval(), checkpoint, hashlib.sha256(payload).hexdigest()


@torch.inference_mode()
def region_groups(model, features, proposal_ids, chunk: int, threshold: float):
    height, width = proposal_ids.shape
    embeddings = model.embedding(features).flatten(2).transpose(1, 2)[0]
    group_map = np.zeros((height, width), dtype=np.int32)
    next_group = 0
    region_ids = np.unique(proposal_ids)
    for proposal in region_ids:
        indices = np.flatnonzero(proposal_ids.reshape(-1) == proposal)
        points = embeddings[torch.as_tensor(indices, device=features.device)]
        count = len(points)
        if count == 1:
            labels = np.ones(1, dtype=np.int32)
        else:
            probabilities = np.empty((count, count), dtype=np.float32)
            for start in range(0, count, chunk):
                logits = model.pair_logits(points[start:start + chunk, None, :],
                                           points[None, :, :])
                probabilities[start:start + chunk] = logits.sigmoid().cpu().numpy()
            labels = complete_link_groups(probabilities, threshold)
        labels = labels.astype(np.int32)
        for local_group in np.unique(labels):
            next_group += 1
            local_indices = indices[labels == local_group]
            group_map.reshape(-1)[local_indices] = next_group
    return group_map, region_ids.astype(np.int32), np.unique(group_map)


def split_groups_by_regions(group_map: np.ndarray, proposal_ids: np.ndarray) -> np.ndarray:
    """Give each (predicted group, Otsu region) intersection its own ID."""
    pairs = np.stack((group_map.ravel(), proposal_ids.ravel()), axis=1)
    _, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return (inverse.reshape(group_map.shape) + 1).astype(np.int32)


def largest_outer_contours(group_map: np.ndarray, proposal_ids: np.ndarray) -> np.ndarray:
    """Keep the largest filled Otsu-intersection contour for each color group."""
    if group_map.shape != proposal_ids.shape:
        raise ValueError("Group and Otsu maps must have the same shape")
    candidates = []
    for group in np.unique(group_map):
        if group <= 0:
            continue
        best = None
        for proposal in np.unique(proposal_ids[group_map == group]):
            intersection = ((group_map == group) & (proposal_ids == proposal)).astype(np.uint8)
            contours, _ = cv2.findContours(intersection, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                filled = np.zeros(group_map.shape, dtype=np.uint8)
                cv2.drawContours(filled, [contour], -1, 1, thickness=cv2.FILLED)
                area = int(filled.sum())
                if best is None or area > best[0]:
                    best = (area, filled.astype(bool))
        if best is not None:
            candidates.append((best[0], int(group), best[1]))
    result = np.zeros(group_map.shape, dtype=np.int32)
    for _, group, mask in sorted(candidates, reverse=True, key=lambda item: item[0]):
        result[mask & (result == 0)] = group
    return result


def select_large_components(group_map: np.ndarray, minimum_area: float,
                            opening_size: int = 5) -> np.ndarray:
    """Open each large 4-connected piece, then keep large resulting pieces."""
    if opening_size < 1 or opening_size % 2 != 1:
        raise ValueError("opening_size must be a positive odd number")
    minimum_pixels = int(np.ceil(group_map.size * minimum_area))
    selected = np.zeros(group_map.shape, dtype=np.int32)
    connectivity = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (opening_size, opening_size))
    next_id = 0
    for group in np.unique(group_map):
        if group <= 0:
            continue
        pieces, count = ndimage.label(group_map == group, structure=connectivity)
        sizes = np.bincount(pieces.ravel())
        for piece in range(1, count + 1):
            if sizes[piece] >= minimum_pixels:
                opened = cv2.morphologyEx((pieces == piece).astype(np.uint8),
                                          cv2.MORPH_OPEN, kernel)
                cleaned, cleaned_count = ndimage.label(opened, structure=connectivity)
                cleaned_sizes = np.bincount(cleaned.ravel())
                for component in range(1, cleaned_count + 1):
                    if cleaned_sizes[component] >= minimum_pixels:
                        next_id += 1
                        selected[cleaned == component] = next_id
    return selected


def comparison_image(base: np.ndarray, proposal_ids: np.ndarray,
                     group_map: np.ndarray, minimum_area: float,
                     opening_size: int = 5):
    height, width = group_map.shape
    selected = select_large_components(group_map, minimum_area, opening_size)
    result = base.astype(np.float32).copy()
    for component in range(1, int(selected.max()) + 1):
        hue = ((component - 1) * 0.61803398875 + .08) % 1.0
        import colorsys
        tint = np.asarray(colorsys.hsv_to_rgb(hue, .82, .98), dtype=np.float32) * 255
        support = selected == component
        result[support] = .5 * result[support] + .5 * tint
    overlay = np.rint(result).clip(0, 255).astype(np.uint8)
    canvas = Image.new("RGB", (2 * width, height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((2, 4), "Input", fill="black")
    draw.text((width + 2, 4), "Exp-E regions", fill="black")
    canvas.paste(Image.fromarray(base), (0, 22))
    canvas.paste(Image.fromarray(overlay), (width, 22))
    return canvas, ((selected > 0).astype(np.uint8) * 255), int(selected.max())


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select a visible GPU")
    model, checkpoint, checkpoint_hash = load_model(args.checkpoint, device)
    paths = sorted(args.input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNG images found in {args.input}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}")
    for folder in ("comparison", "region_ids", "color_group_ids", "selected_masks"):
        (args.output / folder).mkdir(parents=True, exist_ok=args.overwrite)
    records = []
    for path in tqdm(paths, desc="Exp-E region inference", unit="image"):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        display = rgb
        if args.display_dir is not None:
            display_path = args.display_dir / f"{path.stem}.jpg"
            with Image.open(display_path) as image:
                display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            if display.shape != rgb.shape:
                raise ValueError(f"JPG/input size mismatch: {path.name}")
        proposals, _ = gray_otsu_regions(rgb)
        features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None]
                            .float().to(device) / 255, "srgb")
        grouping_regions = (proposals if args.order == "otsu-first" else
                            np.ones(proposals.shape, dtype=np.uint16))
        groups, region_ids, group_ids = region_groups(
            model, features, grouping_regions, args.chunk, args.same_probability)
        refined_groups = (split_groups_by_regions(groups, proposals)
                          if args.order == "group-first" else groups)
        panel, selected, selected_count = comparison_image(
            display, proposals, refined_groups, args.area_percent / 100,
            args.opening_size)
        panel.save(args.output / "comparison" / f"{path.stem}.png")
        Image.fromarray(proposals).save(args.output / "region_ids" / f"{path.stem}.png")
        Image.fromarray(groups.astype(np.uint16)).save(
            args.output / "color_group_ids" / f"{path.stem}.png")
        Image.fromarray(selected).save(args.output / "selected_masks" / f"{path.stem}.png")
        records.append({"sample": path.name, "candidate_regions": len(np.unique(proposals)),
                        "color_groups": len(np.unique(group_ids)),
                        "selected_regions": selected_count,
                        "selected_pixels": int(selected.sum() // 255)})
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"checkpoint": str(args.checkpoint.resolve()),
               "checkpoint_sha256": checkpoint_hash, "epoch": checkpoint["epoch"],
               "input": str(args.input.resolve()), "images": len(records),
               "same_probability": args.same_probability,
               "area_percent": args.area_percent, "opening_size": args.opening_size,
               "order": args.order,
               "device": str(device)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-e-addv6-bilateral-exp-b/best.pt")
    parser.add_argument("--input", type=Path, default=Path(
        "../../../data/v3/norm_srgb_v2_bilateral_filtered"))
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_bilateral_exp_e_best")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--order", choices=("otsu-first", "group-first"),
                        default="otsu-first")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            args.chunk < 1 or args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    if not args.input.is_absolute():
        args.input = (ROOT / args.input).resolve()
    if args.display_dir is not None and not args.display_dir.is_absolute():
        args.display_dir = (ROOT / args.display_dir).resolve()
    run(args)


if __name__ == "__main__":
    main()
