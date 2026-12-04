"""Render V6 B/E and learned V7 Exp-D branch/fusion comparisons."""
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
EXPERIMENT = V7.parent
PUREMASK = EXPERIMENT.parent
V6_MAPS = V7 / "exp_a/results/v6_exact_maps"
RAW_INPUT = PUREMASK / "data/v3/norm_srgb_v2"
FILTERED_INPUT = PUREMASK / "data/v3/norm_srgb_v2_bilateral_filtered"
DISPLAY = PUREMASK / "data/v3/jpg"
sys.path.insert(0, str(V7))
sys.path.insert(0, str(EXPERIMENT / "v5/common"))
from exp_d.model import ARCHITECTURE, DualBranchRelation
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
    distance = 1. - (probabilities + probabilities.T) * .5
    np.fill_diagonal(distance, 0.)
    tree = linkage(squareform(distance.clip(0, 1), checks=False), method="average")
    return fcluster(tree, t=1. - threshold,
                    criterion="distance").astype(np.int32)


@torch.inference_mode()
def infer_groups(model, raw_rgb, bilateral_rgb, device, chunk, threshold):
    raw = torch.from_numpy(raw_rgb).permute(2, 0, 1)[None].float().to(device) / 255
    bilateral = torch.from_numpy(bilateral_rgb).permute(2, 0, 1)[None].float().to(device) / 255
    raw_uv = pixel_uv(raw, "srgb")
    bilateral_uv = pixel_uv(bilateral, "srgb")
    b_embedding = model.b_branch.embedding(raw_uv)
    c_embedding = model.c_branch.embedding(bilateral_uv)
    fused_embedding = model.fusion_embedding(
        torch.cat((b_embedding, c_embedding), dim=1))
    b_features = b_embedding.flatten(2).transpose(1, 2)[0]
    c_features = c_embedding.flatten(2).transpose(1, 2)[0]
    fused_features = fused_embedding.flatten(2).transpose(1, 2)[0]
    count = b_features.shape[0]
    probabilities = {key: np.empty((count, count), dtype=np.float32)
                     for key in ("b", "c", "fused")}
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        b_logits = model.b_branch.pair_logits(
            b_features[start:stop, None, :], b_features[None, :, :])
        c_logits = model.c_branch.pair_logits(
            c_features[start:stop, None, :], c_features[None, :, :])
        fused_logits = model.fused_pair_logits(
            fused_features[start:stop, None, :], fused_features[None, :, :])
        probabilities["b"][start:stop] = b_logits.sigmoid().cpu().numpy()
        probabilities["c"][start:stop] = c_logits.sigmoid().cpu().numpy()
        probabilities["fused"][start:stop] = fused_logits.sigmoid().cpu().numpy()
    h, w = raw_rgb.shape[:2]
    return {key: cluster_relations(value, threshold).reshape(h, w)
            for key, value in probabilities.items()}


def render_comparison(display, maps, scale=3):
    titles = ("V6 B | raw", "V6 E | bilateral", "Exp-D B branch",
              "Exp-D C branch", "Exp-D learned fusion")
    h, w = display.shape[:2]
    canvas = Image.new("RGB", (len(maps) * w * scale, h * scale + 26), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, region_map) in enumerate(zip(titles, maps)):
        x = index * w * scale
        draw.text((x + 4, 5), title, fill="black")
        panel = region_overlay(display, region_map)
        canvas.paste(panel.resize((w * scale, h * scale), Image.Resampling.NEAREST),
                     (x, 26))
    return canvas


def run(args):
    payload = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu",
                            weights_only=False)
    if (checkpoint.get("architecture") != ARCHITECTURE or
            checkpoint.get("experiment") != "exp-d"):
        raise ValueError("Expected V7 Exp-D checkpoint")
    config = checkpoint["config"]
    model = DualBranchRelation(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    device = torch.device(args.device)
    model.to(device).eval()

    maps_info = json.loads((V6_MAPS / "summary.json").read_text())
    if maps_info["images"] != 834:
        raise ValueError("Expected exact V6 final maps for 834 images")
    names = sorted(path.stem for path in (V6_MAPS / "b_region_ids").glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    args.output.mkdir(parents=True)
    for folder in ("comparison", "b_branch_region_ids", "c_branch_region_ids",
                   "fused_region_ids", "fused_masks"):
        (args.output / folder).mkdir()
    records = []
    for stem in tqdm(names, desc="V7 Exp-D inference", unit="image"):
        raw = read_rgb(RAW_INPUT / f"{stem}.png")
        bilateral = read_rgb(FILTERED_INPUT / f"{stem}.png")
        display = read_rgb(DISPLAY / f"{stem}.jpg")
        b_v6 = np.asarray(Image.open(V6_MAPS / "b_region_ids" / f"{stem}.png"),
                          dtype=np.int32)
        e_v6 = np.asarray(Image.open(V6_MAPS / "e_region_ids" / f"{stem}.png"),
                          dtype=np.int32)
        predictions = infer_groups(model, raw, bilateral, device,
                                   args.chunk, args.same_probability)
        cleaned = {name: clean_large_regions(groups, args.area_percent / 100,
                                              args.opening_size)
                  for name, groups in predictions.items()}
        maps = [b_v6, e_v6, cleaned["b"], cleaned["c"], cleaned["fused"]]
        render_comparison(display, maps).save(
            args.output / "comparison" / f"{stem}.png")
        for name in ("b", "c", "fused"):
            Image.fromarray(cleaned[name].astype(np.uint16)).save(
                args.output / f"{name}_branch_region_ids" / f"{stem}.png"
                if name in ("b", "c") else
                args.output / "fused_region_ids" / f"{stem}.png")
        fused_mask = (cleaned["fused"] > 0).astype(np.uint8) * 255
        Image.fromarray(fused_mask).save(args.output / "fused_masks" / f"{stem}.png")
        records.append({"sample": stem, "image_pixels": int(raw.shape[0] * raw.shape[1]),
                        "v6_b_pixels": int((b_v6 > 0).sum()),
                        "v6_e_pixels": int((e_v6 > 0).sum()),
                        "exp_d_b_pixels": int((cleaned["b"] > 0).sum()),
                        "exp_d_c_pixels": int((cleaned["c"] > 0).sum()),
                        "exp_d_fused_pixels": int((cleaned["fused"] > 0).sum())})
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"checkpoint": str(args.checkpoint.resolve()),
               "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
               "epoch": checkpoint["epoch"], "images": len(records),
               "same_probability": args.same_probability,
               "opening_size": args.opening_size,
               "area_percent": args.area_percent,
               "columns": ["V6 B", "V6 E", "Exp-D B branch", "Exp-D C branch",
                           "Exp-D learned fusion"]}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "runs/exp-d-learned-v6b-v7c-fusion/best.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_v6b_v7c_learned_fusion")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.chunk < 1 or not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1 or args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
