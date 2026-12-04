"""Infer Exp-D on v3 and render JPG comparisons with 5x5 region cleanup."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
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
sys.path.insert(0, str(V5 / "exp_b"))
sys.path.insert(0, str(V5 / "exp_C"))
from infer_exp_b_full import connected_components_by_color, infer_full_groups
from uv_residual import ARCHITECTURE, UVResidualMLP, pixel_uv
from model import clean_large_regions
from comparison import paired_display, render_comparison


@torch.inference_mode()
def run(args, model_class=UVResidualMLP, expected_architecture=ARCHITECTURE,
        expected_experiment="exp-d", label="exp-d", feature_fn=pixel_uv):
    payload = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if (checkpoint.get("architecture") != expected_architecture or
            checkpoint.get("experiment") != expected_experiment):
        raise ValueError("Expected V5 Exp-D best checkpoint")
    config = checkpoint["config"]
    model = model_class(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    device = torch.device(args.device)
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
    cluster_workers = max(1, getattr(args, "cluster_workers", 1))

    def save_result(path, base, cluster_future):
        groups = cluster_future.result()
        raw_regions, _ = connected_components_by_color(groups)
        clean = clean_large_regions(groups, args.area_percent / 100, args.opening_size)
        for folder, labels in (("color_groups", groups), ("raw_regions", raw_regions),
                               ("clean_regions", clean)):
            Image.fromarray(labels.astype(np.uint16)).save(args.output / folder / f"{path.stem}.png")
        Image.fromarray(((clean > 0) * 255).astype(np.uint8)).save(
            args.output / "selected_masks" / f"{path.stem}.png")
        render_comparison(base, clean, args.alpha, label).save(
            args.output / "comparison" / f"{path.stem}.png")
        records.append({"sample": path.name,
                        "color_groups": int(len(np.unique(groups))),
                        "raw_regions": int(raw_regions.max()),
                        "selected_regions": int(clean.max()),
                        "selected_pixels": int((clean > 0).sum())})

    pending = []
    with ThreadPoolExecutor(max_workers=cluster_workers) as cluster_pool:
        for path in tqdm(paths, desc=f"Exp-D best epoch {checkpoint['epoch']}", unit="image"):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            base = paired_display(path, args.display_dir)
            if base.shape != rgb.shape:
                raise ValueError(f"JPG/input size mismatch: {path.name}")
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
            cluster_future = infer_full_groups(
                model, feature_fn(x, config["input_color_space"]), args.chunk,
                args.same_probability, cluster_executor=cluster_pool)
            pending.append((path, base, cluster_future))
            if len(pending) >= cluster_workers:
                save_result(*pending.pop(0))
        for result in pending:
            save_result(*result)
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
        "input": str(args.input.resolve()), "display": str(args.display_dir.resolve()),
        "images": len(records), "same_probability": args.same_probability,
        "area_percent": args.area_percent, "opening_size": args.opening_size,
        "device": str(device)}, indent=2) + "\n")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=root / "runs/exp-d-addv4-id-sampled/best.pt")
    parser.add_argument("--input", type=Path, default=root / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path, default=root / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path, default=root / "results/v3_norm_srgb_v2_best_5x5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cluster-workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            not 0 <= args.alpha <= 1 or args.chunk < 1 or
            args.limit is not None and args.limit < 1 or args.cluster_workers < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
