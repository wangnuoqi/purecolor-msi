"""Visualize image-edge splits of V5 D and V6 B large color regions."""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from compare_v5d_v6bc_v3 import PairedImages, one_image, overlay
from compare_ab_v3 import A_ARCHITECTURE, UVResidualMLP, clean_large_regions
from compare_ab_v3 import infer_full_groups, load_model, pixel_uv
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation

ROOT = Path(__file__).resolve().parent


def split_on_long_edges(regions: np.ndarray, input_rgb: np.ndarray,
                        min_fraction: float = .1):
    """Split predicted regions along Lab edges from the model input."""
    height, width = regions.shape
    minimum = int(np.ceil(regions.size * min_fraction))
    lab = cv2.cvtColor(input_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (3, 3), 0)
    gradients = [cv2.Sobel(channel, cv2.CV_32F, dx, dy, ksize=3)
                 for channel in cv2.split(lab) for dx, dy in ((1, 0), (0, 1))]
    magnitude = np.sqrt(sum(gradient * gradient for gradient in gradients))
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    result = np.zeros_like(regions, dtype=np.int32)
    next_id = 0
    changed = 0
    for region_id in np.unique(regions):
        if region_id == 0:
            continue
        region = regions == region_id
        threshold, _ = cv2.threshold(magnitude[region].reshape(-1, 1), 0, 255,
                                     cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        edge_barrier = ((magnitude > threshold) & region).astype(np.uint8)
        edge_barrier = cv2.morphologyEx(edge_barrier, cv2.MORPH_CLOSE, close_kernel)
        count, components, stats, _ = cv2.connectedComponentsWithStats(
            (region & (edge_barrier == 0)).astype(np.uint8), connectivity=4)
        kept = [part for part in range(1, count)
                if stats[part, cv2.CC_STAT_AREA] >= minimum]
        if not kept:
            continue
        retained = sum(int(stats[part, cv2.CC_STAT_AREA]) for part in kept)
        if len(kept) > 1 or retained != int(region.sum()):
            changed += 1
        for part in kept:
            next_id += 1
            result[components == part] = next_id
    return result, changed


def render_triptych(display, original, split, alpha, name):
    height, width = original.shape
    canvas = Image.new("RGB", (3 * width, height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(("JPG", "Original", "Edge")):
        draw.text((index * width + 2, 4), title, fill="black")
    canvas.paste(Image.fromarray(display), (0, 22))
    canvas.paste(overlay(display, original, alpha), (width, 22))
    canvas.paste(overlay(display, split, alpha), (2 * width, 22))
    return canvas


def save_png(image: Image.Image, path: Path, attempts: int = 5):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    for attempt in range(attempts):
        try:
            temporary.write_bytes(buffer.getvalue())
            os.replace(temporary, path)
            return
        except OSError:
            temporary.unlink(missing_ok=True)
            if attempt + 1 == attempts:
                raise
            time.sleep(.1 * (attempt + 1))


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; set CUDA_VISIBLE_DEVICES")
    if args.output.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}")
    dataset = PairedImages(args.input, args.display_dir)
    if args.sample:
        dataset.paths = [path for path in dataset.paths if path.stem == args.sample]
    if not dataset.paths:
        raise ValueError(f"No PNG inputs in {args.input}")
    device = torch.device("cuda:0")
    v5, v5_info = load_model(args.v5_checkpoint, A_ARCHITECTURE, "exp-d",
                             UVResidualMLP, device)
    b, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                           ContextUVRelation, device)
    metadata = {"v5_d": v5_info, "v6_b": b_info,
                "input": str(args.input.resolve()), "display": str(args.display_dir.resolve()),
                "images": len(dataset), "workers": args.workers, "device": str(device),
                "same_probability": args.same_probability, "area_percent": args.area_percent,
                "opening_size": args.opening_size, "alpha": args.alpha,
                "edge": "Otsu threshold on per-region Sobel gradient magnitude in Gaussian 3x3 Lab from norm_srgb_v2 input; 3x3 close; 4-connected split; discard pieces below 10% of full image"}
    manifest = args.output / "run.json"
    if args.resume:
        if not manifest.is_file() or json.loads(manifest.read_text()) != metadata:
            raise ValueError("Resume metadata mismatch")
    else:
        args.output.mkdir(parents=True, exist_ok=args.overwrite)
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    folders = {name: args.output / name / "comparison" for name in ("v5_d", "v6_b")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers,
                        collate_fn=one_image, persistent_workers=args.workers > 0)
    new_count = 0
    for filename, rgb, display in tqdm(loader, desc="V5 D / V6 B edge split", unit="image"):
        if (not args.overwrite and
                all((folder / filename).is_file() for folder in folders.values())):
            continue
        if args.max_new is not None and new_count >= args.max_new:
            break
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
        uv = pixel_uv(x, "srgb")
        for name, model in (("v5_d", v5), ("v6_b", b)):
            groups = infer_full_groups(model, uv, args.chunk, args.same_probability)
            original = clean_large_regions(groups, args.area_percent / 100, args.opening_size)
            split, _ = split_on_long_edges(original, rgb, args.area_percent / 100)
            save_png(render_triptych(display, original, split, args.alpha, name),
                     folders[name] / filename)
        new_count += 1
    if all(all((folder / path.name).is_file() for folder in folders.values())
           for path in dataset.paths):
        (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path, default=ROOT / "../../data/v3/jpg")
    parser.add_argument("--v5-checkpoint", type=Path,
                        default=ROOT / "results/v5d_v6bd_checkpoint_snapshots/v5_d.pt")
    parser.add_argument("--b-checkpoint", type=Path,
                        default=ROOT / "results/v5d_v6bd_checkpoint_snapshots/v6_b.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_norm_srgb_v2_v5d_v6b_input_otsu")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--sample", type=str)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    args = parser.parse_args()
    if (args.workers < 0 or args.chunk < 1 or
            args.max_new is not None and args.max_new < 1 or
            not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1 or not 0 <= args.alpha <= 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
