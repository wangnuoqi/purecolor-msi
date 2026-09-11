#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单图可视化 feat_extract_v3 的 patch 亮度筛选逻辑。

输出内容：
1) 原图
2) 全图 mid-brightness mask 叠加图
3) patch 网格图，标出每个 patch 的有效像素比例、阈值和是否触发 fallback
4) patch 有效像素比例热力图
5) patch mean RG 热力图（R/G 两张）
6) 每个 patch 的统计信息 CSV / JSON

示例：
python3 /mnt/d/nuoqi/Pure-Color/RGB-Feature/visualize_patch_mask_v3.py \
  --image_path /mnt/d/nuoqi/Pure-Color/RGB-Feature/png-left-yue/10_board_0010.png \
  --output_dir /mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v3-mask-debug \
  --grid_size 6 \
  --brightness_low_percentile 20 \
  --brightness_high_percentile 80 \
  --min_valid_ratio 0.10 \
  --min_valid_pixels 0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from feat_extract_v3 import (
    _global_mid_brightness_mask,
    _patch_edges,
    _read_image_lossless,
)


def _mean_rg_from_pixels(pixels: np.ndarray) -> np.ndarray:
    rgb_mean = pixels.mean(axis=0)
    s = float(rgb_mean.sum())
    if s <= 0:
        return np.array([0.0, 0.0], dtype=np.float64)
    return np.array([rgb_mean[0] / s, rgb_mean[1] / s], dtype=np.float64)


def analyze_patch_mask_logic(
    img: np.ndarray,
    grid_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Dict:
    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)

    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    patch_rows: List[Dict] = []
    valid_ratio_grid = np.zeros((grid_size, grid_size), dtype=np.float64)
    fallback_grid = np.zeros((grid_size, grid_size), dtype=np.float64)
    r_grid = np.zeros((grid_size, grid_size), dtype=np.float64)
    g_grid = np.zeros((grid_size, grid_size), dtype=np.float64)

    patch_id = 0
    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]

            pixels_all = patch.reshape(-1, 3).astype(np.float64)
            mask_flat = patch_mask.reshape(-1)
            valid_count = int(mask_flat.sum())
            total_count = int(mask_flat.size)
            ratio_threshold_count = int(total_count * min_valid_ratio)
            effective_threshold = max(min_valid_pixels, ratio_threshold_count)
            use_mask = valid_count >= effective_threshold
            pixels_used = pixels_all[mask_flat] if use_mask else pixels_all
            mean_rg = _mean_rg_from_pixels(pixels_used)

            valid_ratio = valid_count / max(total_count, 1)
            valid_ratio_grid[gy, gx] = valid_ratio
            fallback_grid[gy, gx] = 0.0 if use_mask else 1.0
            r_grid[gy, gx] = float(mean_rg[0])
            g_grid[gy, gx] = float(mean_rg[1])

            patch_rows.append(
                {
                    "patch_id": int(patch_id),
                    "grid_row": int(gy),
                    "grid_col": int(gx),
                    "bbox": [int(x0), int(y0), int(x1), int(y1)],
                    "patch_h": int(y1 - y0),
                    "patch_w": int(x1 - x0),
                    "total_pixels": int(total_count),
                    "valid_pixels": int(valid_count),
                    "valid_ratio": float(valid_ratio),
                    "ratio_threshold_count": int(ratio_threshold_count),
                    "min_valid_pixels": int(min_valid_pixels),
                    "effective_threshold": int(effective_threshold),
                    "use_mask_pixels": bool(use_mask),
                    "fallback_to_all_pixels": bool(not use_mask),
                    "mean_r_chroma": float(mean_rg[0]),
                    "mean_g_chroma": float(mean_rg[1]),
                }
            )
            patch_id += 1

    return {
        "global_mask": global_mask,
        "patch_rows": patch_rows,
        "valid_ratio_grid": valid_ratio_grid,
        "fallback_grid": fallback_grid,
        "r_grid": r_grid,
        "g_grid": g_grid,
        "ys": ys,
        "xs": xs,
    }


def _plot_grid_lines(ax, xs: np.ndarray, ys: np.ndarray, color: str = "yellow") -> None:
    for x in xs[1:-1]:
        ax.axvline(x=x - 0.5, color=color, linewidth=0.8)
    for y in ys[1:-1]:
        ax.axhline(y=y - 0.5, color=color, linewidth=0.8)


def _overlay_mask(img: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float) -> np.ndarray:
    base = img.astype(np.float32)
    if base.max() > 1.0:
        base = base / 255.0
    out = base.copy()
    overlay = np.broadcast_to(color.reshape(1, 1, 3), out.shape)
    mask3 = mask[..., None].astype(np.float32)
    out = out * (1.0 - alpha * mask3) + overlay * (alpha * mask3)
    return np.clip(out, 0.0, 1.0)


def plot_debug_figure(
    image_path: Path,
    img: np.ndarray,
    analysis: Dict,
    out_path: Path,
    grid_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = analysis["xs"]
    ys = analysis["ys"]
    global_mask = analysis["global_mask"]
    patch_rows = analysis["patch_rows"]
    valid_ratio_grid = analysis["valid_ratio_grid"]
    fallback_grid = analysis["fallback_grid"]
    r_grid = analysis["r_grid"]
    g_grid = analysis["g_grid"]

    valid_overlay = _overlay_mask(img, global_mask, np.array([0.10, 0.85, 0.25], dtype=np.float32), 0.42)
    invalid_overlay = _overlay_mask(valid_overlay, ~global_mask, np.array([0.95, 0.15, 0.15], dtype=np.float32), 0.18)

    fig = plt.figure(figsize=(20, 12), dpi=180)

    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(img)
    ax1.set_title(f"Original | {image_path.name}", fontsize=10)
    ax1.axis("off")
    _plot_grid_lines(ax1, xs, ys)

    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(invalid_overlay)
    ax2.set_title(
        (
            "Global mid-brightness mask overlay\n"
            f"green=kept, red=filtered | p=[{brightness_low_percentile:.1f}, {brightness_high_percentile:.1f}]"
        ),
        fontsize=10,
    )
    ax2.axis("off")
    _plot_grid_lines(ax2, xs, ys)

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(img)
    ax3.set_title(
        (
            "Patch decision view\n"
            f"min_valid_ratio={min_valid_ratio:.3f}, min_valid_pixels={min_valid_pixels}"
        ),
        fontsize=10,
    )
    ax3.axis("off")
    _plot_grid_lines(ax3, xs, ys)
    for row in patch_rows:
        x0, y0, x1, y1 = row["bbox"]
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        fallback = row["fallback_to_all_pixels"]
        text = (
            f"id={row['patch_id']}\n"
            f"v={row['valid_pixels']}/{row['total_pixels']}\n"
            f"r={row['valid_ratio']:.2f}\n"
            f"{'fallback' if fallback else 'mask'}"
        )
        ax3.text(
            cx,
            cy,
            text,
            color="white",
            fontsize=7,
            ha="center",
            va="center",
            bbox={
                "facecolor": "#d62828" if fallback else "#2a9d8f",
                "alpha": 0.62,
                "pad": 0.7,
                "edgecolor": "none",
            },
        )

    ax4 = fig.add_subplot(2, 3, 4)
    im4 = ax4.imshow(valid_ratio_grid, vmin=0.0, vmax=1.0, cmap="viridis")
    ax4.set_title("Patch valid ratio", fontsize=10)
    ax4.set_xlabel("grid col")
    ax4.set_ylabel("grid row")
    ax4.set_xticks(range(grid_size))
    ax4.set_yticks(range(grid_size))
    for gy in range(grid_size):
        for gx in range(grid_size):
            ax4.text(gx, gy, f"{valid_ratio_grid[gy, gx]:.2f}", ha="center", va="center", fontsize=7, color="white")
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    ax5 = fig.add_subplot(2, 3, 5)
    im5 = ax5.imshow(r_grid, vmin=0.0, vmax=1.0, cmap="magma")
    ax5.set_title("Patch mean r chroma", fontsize=10)
    ax5.set_xlabel("grid col")
    ax5.set_ylabel("grid row")
    ax5.set_xticks(range(grid_size))
    ax5.set_yticks(range(grid_size))
    for gy in range(grid_size):
        for gx in range(grid_size):
            ax5.text(gx, gy, f"{r_grid[gy, gx]:.3f}", ha="center", va="center", fontsize=7, color="white")
    plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)

    ax6 = fig.add_subplot(2, 3, 6)
    im6 = ax6.imshow(g_grid, vmin=0.0, vmax=1.0, cmap="cividis")
    ax6.set_title("Patch mean g chroma", fontsize=10)
    ax6.set_xlabel("grid col")
    ax6.set_ylabel("grid row")
    ax6.set_xticks(range(grid_size))
    ax6.set_yticks(range(grid_size))
    n_fallback = int(fallback_grid.sum())
    for gy in range(grid_size):
        for gx in range(grid_size):
            ax6.text(gx, gy, f"{g_grid[gy, gx]:.3f}", ha="center", va="center", fontsize=7, color="white")
    plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Patch brightness-mask debug | grid={grid_size} | fallback patches={n_fallback}/{grid_size * grid_size}",
        fontsize=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def save_outputs(
    image_path: Path,
    img: np.ndarray,
    analysis: Dict,
    out_dir: Path,
) -> Dict[str, Path]:
    try:
        import imageio.v3 as iio
    except Exception:  # pragma: no cover
        import imageio as iio

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    mask_path = out_dir / f"{stem}_global_mask.png"
    patch_json_path = out_dir / f"{stem}_patch_stats.json"
    patch_csv_path = out_dir / f"{stem}_patch_stats.csv"

    iio.imwrite(mask_path, (analysis["global_mask"].astype(np.uint8) * 255))

    with open(patch_json_path, "w", encoding="utf-8") as f:
        json.dump(analysis["patch_rows"], f, ensure_ascii=False, indent=2)

    with open(patch_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(analysis["patch_rows"][0].keys()))
        writer.writeheader()
        writer.writerows(analysis["patch_rows"])

    return {
        "mask_path": mask_path,
        "patch_json_path": patch_json_path,
        "patch_csv_path": patch_csv_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize feat_extract_v3 patch brightness-mask logic for a single image."
    )
    parser.add_argument("--image_path", type=Path, required=True, help="要分析的单张图像路径。")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v3-mask-debug"),
        help="输出目录。",
    )
    parser.add_argument("--grid_size", type=int, default=6, help="patch 网格大小。")
    parser.add_argument(
        "--brightness_low_percentile",
        type=float,
        default=5.0,
        help="全图亮度掩码下界百分位。",
    )
    parser.add_argument(
        "--brightness_high_percentile",
        type=float,
        default=95.0,
        help="全图亮度掩码上界百分位。",
    )
    parser.add_argument(
        "--min_valid_ratio",
        type=float,
        default=0.10,
        help="patch 内有效像素最小占比，达不到则 fallback 到整块像素。",
    )
    parser.add_argument(
        "--min_valid_pixels",
        type=int,
        default=0,
        help="patch 内有效像素最小数量，和 min_valid_ratio 取更严格条件。",
    )
    args = parser.parse_args()

    if args.grid_size <= 0:
        raise ValueError("--grid_size must be > 0")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")
    if not (0.0 <= args.min_valid_ratio <= 1.0):
        raise ValueError("--min_valid_ratio must be in [0, 1]")
    if args.min_valid_pixels < 0:
        raise ValueError("--min_valid_pixels must be >= 0")
    if not args.image_path.exists():
        raise FileNotFoundError(f"Image not found: {args.image_path}")

    img = _read_image_lossless(args.image_path)
    analysis = analyze_patch_mask_logic(
        img=img,
        grid_size=args.grid_size,
        brightness_low_percentile=args.brightness_low_percentile,
        brightness_high_percentile=args.brightness_high_percentile,
        min_valid_ratio=args.min_valid_ratio,
        min_valid_pixels=args.min_valid_pixels,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = args.output_dir / f"{args.image_path.stem}_mask_debug.png"
    plot_debug_figure(
        image_path=args.image_path,
        img=img,
        analysis=analysis,
        out_path=fig_path,
        grid_size=args.grid_size,
        brightness_low_percentile=args.brightness_low_percentile,
        brightness_high_percentile=args.brightness_high_percentile,
        min_valid_ratio=args.min_valid_ratio,
        min_valid_pixels=args.min_valid_pixels,
    )
    extra_paths = save_outputs(args.image_path, img, analysis, args.output_dir)

    print("Done.")
    print(f"Image: {args.image_path}")
    print(f"Figure: {fig_path}")
    print(f"Mask PNG: {extra_paths['mask_path']}")
    print(f"Patch CSV: {extra_paths['patch_csv_path']}")
    print(f"Patch JSON: {extra_paths['patch_json_path']}")


if __name__ == "__main__":
    main()
