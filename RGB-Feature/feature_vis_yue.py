#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Randomly sample images from pure/mix datasets and visualize 4 rg feature points.

For each sampled image, generate one scatter figure with:
- 4 chromaticity points: max/mean/brightest/darkest
- point coordinates annotated on the plot
- pairwise distance stats: min / mean / max annotated on the plot
"""

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] >= 4:
        img = img[..., :3]
    return img


def _chromaticity_from_rgb(rgb: np.ndarray) -> np.ndarray:
    s = np.sum(rgb, axis=-1, keepdims=True)
    s_safe = np.where(s == 0, 1.0, s)
    rg = rgb[..., :2] / s_safe
    rg = np.where(s == 0, 0.0, rg)
    return rg


def extract_four_features(img: np.ndarray) -> np.ndarray:
    """Extract four (r,g) points with G-channel mask in [5%, 95%]."""
    img_f = img.astype(np.float64, copy=False)

    if np.issubdtype(img.dtype, np.integer):
        g_max_value = float(np.iinfo(img.dtype).max)
    elif np.issubdtype(img.dtype, np.floating):
        g_max_value = (
            1.0
            if float(np.nanmax(img_f[..., 1])) <= 1.5
            else float(np.nanmax(img_f[..., 1]))
        )
    else:  # pragma: no cover
        g_max_value = float(np.nanmax(img_f[..., 1]))

    g_low = 0.05 * g_max_value
    g_high = 0.95 * g_max_value
    g_channel = img_f[..., 1]
    mask = (g_channel >= g_low) & (g_channel <= g_high)
    if not np.any(mask):
        mask = np.ones(g_channel.shape, dtype=bool)

    sel = img_f[mask]
    r = sel[:, 0]
    g = sel[:, 1]
    b = sel[:, 2]

    rgb_max = np.array([r.max(), g.max(), b.max()], dtype=np.float64)
    rg_max = _chromaticity_from_rgb(rgb_max)

    rgb_mean = np.array([r.mean(), g.mean(), b.mean()], dtype=np.float64)
    rg_mean = _chromaticity_from_rgb(rgb_mean)

    intensity = r + g + b
    rgb_bright = sel[int(np.argmax(intensity))]
    rg_bright = _chromaticity_from_rgb(rgb_bright)

    rgb_dark = sel[int(np.argmin(intensity))]
    rg_dark = _chromaticity_from_rgb(rgb_dark)

    return np.stack([rg_max, rg_mean, rg_bright, rg_dark], axis=0).astype(np.float64)


def pairwise_stats(points_rg: np.ndarray) -> Tuple[float, float, float, List[float]]:
    dists: List[float] = []
    n = points_rg.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(points_rg[i] - points_rg[j])))

    if not dists:
        return 0.0, 0.0, 0.0, []

    arr = np.array(dists, dtype=np.float64)
    return float(arr.min()), float(arr.mean()), float(arr.max()), dists


def _collect_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def plot_single_image(
    image_path: Path,
    cls_name: str,
    points: np.ndarray,
    min_dist: float,
    mean_dist: float,
    max_dist: float,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["max", "mean", "brightest", "darkest"]
    colors = ["#d62828", "#2a9d8f", "#457b9d", "#222222"]

    x = points[:, 0]
    y = points[:, 1]

    fig = plt.figure(figsize=(6.6, 6.0), dpi=170)
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(x, y, c=colors, s=58, alpha=0.95, edgecolors="white", linewidths=0.5)

    for i, name in enumerate(labels):
        ax.text(
            x[i] + 0.004,
            y[i] + 0.004,
            f"{name}: ({x[i]:.4f}, {y[i]:.4f})",
            fontsize=8,
        )

    info = (
        f"class={cls_name} | {image_path.name}\n"
        f"pairwise dist -> min={min_dist:.6f}, mean={mean_dist:.6f}, max={max_dist:.6f}"
    )
    ax.text(
        0.01,
        0.99,
        info,
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        ha="left",
        bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "#aaaaaa", "pad": 4},
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("r = R/(R+G+B)")
    ax.set_ylabel("g = G/(R+G+B)")
    ax.set_title("4-point chromaticity scatter", fontsize=10)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample N images from mixcolor and purecolor, visualize 4 rg feature points "
            "and annotate pairwise min/mean/max distance per image."
        )
    )
    parser.add_argument(
        "--mix_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/mixcolor"),
        help="mixcolor image directory.",
    )
    parser.add_argument(
        "--pure_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/purecolor"),
        help="purecolor image directory.",
    )
    parser.add_argument(
        "--num_per_class",
        type=int,
        default=5,
        help="number of random images sampled from each class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260326,
        help="random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/yue/check"),
        help="output directory for generated visualization images.",
    )
    args = parser.parse_args()

    if args.num_per_class <= 0:
        raise ValueError("--num_per_class must be > 0")
    if not args.mix_dir.exists():
        raise FileNotFoundError(f"mix_dir not found: {args.mix_dir}")
    if not args.pure_dir.exists():
        raise FileNotFoundError(f"pure_dir not found: {args.pure_dir}")

    mix_paths = _collect_images(args.mix_dir)
    pure_paths = _collect_images(args.pure_dir)

    if not mix_paths:
        raise RuntimeError(f"No images found in {args.mix_dir}")
    if not pure_paths:
        raise RuntimeError(f"No images found in {args.pure_dir}")

    rng = random.Random(args.seed)
    mix_pick = rng.sample(mix_paths, k=min(args.num_per_class, len(mix_paths)))
    pure_pick = rng.sample(pure_paths, k=min(args.num_per_class, len(pure_paths)))

    sampled = [("mix", p) for p in mix_pick] + [("pure", p) for p in pure_pick]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Selected: mix={len(mix_pick)}, pure={len(pure_pick)}")
    print(f"Output dir: {args.out_dir}")

    for cls_name, p in tqdm(sampled, desc="Visualizing", unit="img"):
        img = _read_image_lossless(p)
        points = extract_four_features(img)
        min_dist, mean_dist, max_dist, _ = pairwise_stats(points)

        out_name = f"{cls_name}_{p.stem}_rg_points.png"
        out_path = args.out_dir / out_name
        plot_single_image(
            image_path=p,
            cls_name=cls_name,
            points=points,
            min_dist=min_dist,
            mean_dist=mean_dist,
            max_dist=max_dist,
            out_path=out_path,
        )

        print(
            f"[OK] {cls_name} | {p.name} | "
            f"min={min_dist:.6f}, mean={mean_dist:.6f}, max={max_dist:.6f} | {out_name}"
        )

    print("Done.")


if __name__ == "__main__":
    main()
