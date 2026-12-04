"""Infer ordinary color groups and whole multi-color pattern regions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

V5 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V5 / "exp_b"))
from infer_exp_b_full import cluster_relations, connected_components_by_color
from exp_C.comparison import paired_display, render_comparison
from exp_C.model import clean_large_regions
from exp_f.model import ARCHITECTURE, PatternRelation


@torch.inference_mode()
def infer_groups(model, rgb, chunk, same_probability):
    embedding = model.embed(rgb).flatten(2).transpose(1, 2)[0]
    count = len(embedding)
    probabilities = np.empty((count, count), dtype=np.float32)
    for start in range(0, count, chunk):
        logits = model.pair_logits(embedding[start:start + chunk, None], embedding[None])
        probabilities[start:start + chunk] = logits.float().sigmoid().cpu().numpy()
    return cluster_relations(probabilities, same_probability).reshape(rgb.shape[-2:])


@torch.inference_mode()
def run(args):
    payload = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("experiment") != "exp-f":
        raise ValueError("Expected a V5 Exp-F checkpoint")
    config = checkpoint["config"]
    device = torch.device(args.device)
    model = PatternRelation(config["embedding_dim"], config["branch_width"],
                            config["pair_hidden"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    paths = sorted(path for path in args.input.iterdir() if path.suffix.lower() == ".png")
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNG inputs in {args.input}")
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    for folder in ("comparison", "color_groups", "raw_regions", "clean_regions", "selected_masks"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    (args.output / "checkpoint.pt").write_bytes(payload)
    records = []
    for path in tqdm(paths, desc=f"Exp-F epoch {checkpoint['epoch']}", unit="image"):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        display = paired_display(path, args.display_dir)
        if display.shape != rgb.shape:
            raise ValueError(f"JPG/input size mismatch: {path.name}")
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
        groups = infer_groups(model, x, args.chunk, args.same_probability)
        regions, _ = connected_components_by_color(groups)
        clean = clean_large_regions(groups, args.area_percent / 100, args.opening_size)
        for folder, labels in (("color_groups", groups), ("raw_regions", regions),
                               ("clean_regions", clean)):
            Image.fromarray(labels.astype(np.uint16)).save(args.output / folder / f"{path.stem}.png")
        Image.fromarray(((clean > 0) * 255).astype(np.uint8)).save(
            args.output / "selected_masks" / f"{path.stem}.png")
        render_comparison(display, clean, args.alpha, "exp-f").save(
            args.output / "comparison" / f"{path.stem}.png")
        records.append({"sample": path.name, "color_groups": int(len(np.unique(groups))),
                        "raw_regions": int(regions.max()), "selected_regions": int(clean.max()),
                        "selected_pixels": int((clean > 0).sum())})
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()), "epoch": checkpoint["epoch"],
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
        "input": str(args.input.resolve()), "display": str(args.display_dir.resolve()),
        "images": len(records), "same_probability": args.same_probability,
        "area_percent": args.area_percent, "opening_size": args.opening_size,
        "device": str(device)}, indent=2) + "\n")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=root / "runs/exp-f-multiscale-pattern-groups/best.pt")
    parser.add_argument("--input", type=Path, default=root / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path, default=root / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=root / "results/v3_norm_srgb_v2_exp_f_5x5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            not 0 <= args.alpha <= 1 or args.chunk < 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
