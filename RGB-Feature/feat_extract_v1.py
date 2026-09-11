#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从指定目录随机抽取 5 张图，切分成 4x4 的 16 个 patch。
对每个 patch 计算代表坐标：mean r chromaticity 与 mean g chromaticity，
并为每张图输出一张可视化图（左图为 patch 标号，右图为 rg 色度散点图）。
仅做了 4*4 patch 后的 R G 均值散点可视化
"""
#   using mean R G  as representative color for each patch
#   python3 /mnt/d/nuoqi/Pure-Color/RGB-Feature/feat_extract_v2.py \
#     --num_images 5 \
#     --seed 20260313 \
#     --input_dir /mnt/d/nuoqi/Pure-Color/RGB-Feature/pure-color/pc-filtered \
#     --output_dir /mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/feature-v2/main-color-cluster
import argparse
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


def _read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] >= 4:
        img = img[..., :3]
    return img


def _patch_edges(length: int, n_split: int) -> np.ndarray:
    """返回切分边界，确保覆盖完整范围 [0, length]。"""
    return np.linspace(0, length, n_split + 1, dtype=int)


def _global_mid_brightness_mask(
    img: np.ndarray, low_percentile: float = 20.0, high_percentile: float = 80.0
) -> np.ndarray:
    """
    基于整图 S=R+G+B 的分位区间生成亮度 mask。
    """
    img_f = img.astype(np.float64, copy=False)
    s = img_f.sum(axis=-1)
    s_low = float(np.percentile(s, low_percentile))
    s_high = float(np.percentile(s, high_percentile))
    return (s >= s_low) & (s <= s_high)


def _patch_mean_rg_chromaticity(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float = 0.50,
    min_valid_pixels: int = 0,
) -> np.ndarray:
    """
    优先使用 patch 内被全图亮度 mask 选中的像素计算 RGB 均值，
    若有效像素过少，则回退到 patch 全像素均值。
    r = R/(R+G+B), g = G/(R+G+B)
    """
    if patch.size == 0:
        return np.array([0.0, 0.0], dtype=np.float64)

    pixels = patch.reshape(-1, 3).astype(np.float64)
    mask_flat = patch_mask.reshape(-1)
    valid_count = int(mask_flat.sum())
    total_count = int(mask_flat.size)

    if valid_count >= max(min_valid_pixels, int(total_count * min_valid_ratio)):
        rgb_mean = pixels[mask_flat].mean(axis=0)
    else:
        rgb_mean = pixels.mean(axis=0)

    s = float(rgb_mean.sum())
    if s <= 0:
        return np.array([0.0, 0.0], dtype=np.float64)
    return np.array([rgb_mean[0] / s, rgb_mean[1] / s], dtype=np.float64)


def extract_patch_features(img: np.ndarray, grid_size: int = 4) -> List[Dict]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)
    global_mask = _global_mid_brightness_mask(img, low_percentile=20, high_percentile=80)

    feats: List[Dict] = []
    patch_id = 0
    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            rg = _patch_mean_rg_chromaticity(patch, patch_mask)
            feats.append(
                {
                    "patch_id": patch_id,
                    "grid_row": gy,
                    "grid_col": gx,
                    "bbox": [x0, y0, x1, y1],
                    "r_chroma": float(rg[0]),
                    "g_chroma": float(rg[1]),
                }
            )
            patch_id += 1
    return feats


def plot_single_image_result(
    image_path: Path,
    img: np.ndarray,
    patch_feats: List[Dict],
    out_path: Path,
    grid_size: int = 4,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)

    fig = plt.figure(figsize=(10, 4), dpi=160)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img)
    ax1.set_title(f"{image_path.name} | 4x4 patches", fontsize=9)
    ax1.axis("off")

    for x in xs[1:-1]:
        ax1.axvline(x=x - 0.5, color="yellow", linewidth=0.8)
    for y in ys[1:-1]:
        ax1.axhline(y=y - 0.5, color="yellow", linewidth=0.8)

    for feat in patch_feats:
        x0, y0, x1, y1 = feat["bbox"]
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        ax1.text(
            cx,
            cy,
            str(feat["patch_id"]),
            color="white",
            fontsize=8,
            ha="center",
            va="center",
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 0.8, "edgecolor": "none"},
        )

    ax2 = fig.add_subplot(1, 2, 2)
    rs = [f["r_chroma"] for f in patch_feats]
    gs = [f["g_chroma"] for f in patch_feats]

    ax2.scatter(rs, gs, s=24, c=np.arange(len(rs)), cmap="tab20", alpha=0.95)
    for f in patch_feats:
        ax2.text(
            f["r_chroma"] + 0.003,
            f["g_chroma"] + 0.003,
            str(f["patch_id"]),
            fontsize=7,
        )

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("r chromaticity")
    ax2.set_ylabel("g chromaticity")
    ax2.set_title("Patch mean (r, g) | Global (R+G+B) 20%-80%", fontsize=9)
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Randomly sample images and extract 4x4 patch mean rg chromaticity."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/pure-color/pc-filtered"),
        help="输入图像目录。",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/feature-v2/main-color-cluster"
        ),
        help="可视化与结果输出目录。",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=5,
        help="随机采样图像数量。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260313,
        help="随机种子，保证可复现。",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    image_paths = sorted(
        [
            p
            for p in args.input_dir.rglob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        ]
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {args.input_dir}")

    rng = random.Random(args.seed)
    n_pick = min(args.num_images, len(image_paths))
    picked = rng.sample(image_paths, k=n_pick)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for path in picked:
        img = _read_image_lossless(path)
        feats = extract_patch_features(img, grid_size=4)

        vis_name = f"{path.stem}_patch_rg.png"
        vis_path = args.output_dir / vis_name
        plot_single_image_result(path, img, feats, vis_path, grid_size=4)

        print(f"[OK] {path.name} -> {vis_path.name}")

    print("Done.")
    print(f"Processed images: {len(picked)}")


if __name__ == "__main__":
    main()
