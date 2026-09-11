#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 4x4 patch 的 rg 色度特征，使用 DBSCAN 做 patch 聚类并提取 3 个指标：
1) largest_cluster_area_ratio = 最大颜色簇 patch 数 / 16
2) largest_connected_ratio = 最大颜色簇内部最大连通域 patch 数 / 最大颜色簇 patch 数
3) var_cluster = 最大颜色簇内颜色方差 (mean(||c_i - mu||^2))

输出：
- 每张图的可视化（左图 patch 编号与最大簇高亮，右图 rg 散点 + patch 编号 + DBSCAN 标签）
- 全部输入图的三项指标汇总图（可选单图三子图）
- 指标 CSV 与 JSON
输入必须包含经过VMF/ 

示例：
python3 /mnt/d/nuoqi/Pure-Color/RGB-Feature/feat_extract2_v2.py \
  --input_dir /mnt/d/nuoqi/Pure-Color/RGB-Feature/pure-color/pc-filtered \
  --output_dir /mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/feature-v2/cluster-metrics
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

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
    return np.linspace(0, length, n_split + 1, dtype=int)


def _global_mid_brightness_mask(
    img: np.ndarray, low_percentile: float = 20.0, high_percentile: float = 80.0
) -> np.ndarray:
    img_f = img.astype(np.float64, copy=False)
    s = img_f.sum(axis=-1)
    s_low = float(np.percentile(s, low_percentile))
    s_high = float(np.percentile(s, high_percentile))
    return (s >= s_low) & (s <= s_high)


def _patch_mean_rg_chromaticity(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
) -> np.ndarray:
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


def extract_patch_features(
    img: np.ndarray,
    grid_size: int = 4,
    brightness_low_percentile: float = 20.0,
    brightness_high_percentile: float = 80.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
) -> List[Dict]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)
    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    feats: List[Dict] = []
    patch_id = 0
    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            rg = _patch_mean_rg_chromaticity(
                patch,
                patch_mask,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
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


def _largest_cluster_label(labels: np.ndarray) -> int:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return -1
    counts = Counter(valid.tolist())
    return counts.most_common(1)[0][0]


def _dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """
    轻量 DBSCAN 实现：
    - 输入 points: (N, 2)
    - 输出 labels: (N,), 噪声为 -1，簇标签从 0 开始
    """
    n = points.shape[0]
    if n == 0:
        return np.empty((0,), dtype=int)

    # 预计算邻域（含自身）
    dmat = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    neighbors = [np.where(dmat[i] <= eps)[0].tolist() for i in range(n)]

    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    is_core = np.array([len(neighbors[i]) >= min_samples for i in range(n)], dtype=bool)

    cluster_id = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True

        if not is_core[i]:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        queue = list(neighbors[i])

        q_idx = 0
        while q_idx < len(queue):
            j = queue[q_idx]
            q_idx += 1

            if not visited[j]:
                visited[j] = True
                if is_core[j]:
                    queue.extend(neighbors[j])

            # 可达点（边界点或核心点）归入当前簇
            if labels[j] == -1:
                labels[j] = cluster_id

        cluster_id += 1

    return labels


def _largest_connected_component_size(mask_grid: np.ndarray) -> int:
    h, w = mask_grid.shape
    visited = np.zeros_like(mask_grid, dtype=bool)
    best = 0

    for y in range(h):
        for x in range(w):
            if not mask_grid[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            size = 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask_grid[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            best = max(best, size)
    return best


def compute_metrics_for_image(
    patch_feats: Sequence[Dict],
    grid_size: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> Dict:
    pts = np.array([[f["r_chroma"], f["g_chroma"]] for f in patch_feats], dtype=np.float64)

    labels = _dbscan_labels(pts, eps=dbscan_eps, min_samples=dbscan_min_samples)

    largest_label = _largest_cluster_label(labels)
    n_total = int(pts.shape[0])

    if largest_label < 0:
        largest_count = 0
        largest_cluster_area_ratio = 0.0
        largest_connected_ratio = 0.0
        var_cluster = 0.0
        largest_patch_ids: List[int] = []
    else:
        idx = np.where(labels == largest_label)[0]
        largest_count = int(idx.size)
        largest_cluster_area_ratio = float(largest_count / max(n_total, 1))

        cluster_pts = pts[idx]
        mu = cluster_pts.mean(axis=0)
        var_cluster = float(np.mean(np.sum((cluster_pts - mu) ** 2, axis=1)))

        largest_patch_ids = [int(patch_feats[i]["patch_id"]) for i in idx]

        cluster_mask = np.zeros((grid_size, grid_size), dtype=bool)
        for i in idx:
            gr = int(patch_feats[i]["grid_row"])
            gc = int(patch_feats[i]["grid_col"])
            cluster_mask[gr, gc] = True

        largest_cc = _largest_connected_component_size(cluster_mask)
        largest_connected_ratio = float(largest_cc / max(largest_count, 1))

    return {
        "labels": labels,
        "largest_label": int(largest_label),
        "largest_count": int(largest_count),
        "largest_patch_ids": largest_patch_ids,
        "largest_cluster_area_ratio": float(largest_cluster_area_ratio),
        "largest_connected_ratio": float(largest_connected_ratio),
        "var_cluster": float(var_cluster),
    }


def plot_single_image_result(
    image_path: Path,
    img: np.ndarray,
    patch_feats: Sequence[Dict],
    labels: np.ndarray,
    largest_label: int,
    out_path: Path,
    grid_size: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)

    fig = plt.figure(figsize=(12, 4), dpi=160)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img)
    ax1.set_title(f"{image_path.name} | {grid_size}x{grid_size} patches", fontsize=9)
    ax1.axis("off")

    for x in xs[1:-1]:
        ax1.axvline(x=x - 0.5, color="yellow", linewidth=0.8)
    for y in ys[1:-1]:
        ax1.axhline(y=y - 0.5, color="yellow", linewidth=0.8)

    for i, feat in enumerate(patch_feats):
        x0, y0, x1, y1 = feat["bbox"]
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        in_largest = largest_label >= 0 and int(labels[i]) == int(largest_label)
        ax1.text(
            cx,
            cy,
            str(feat["patch_id"]),
            color="white",
            fontsize=8,
            ha="center",
            va="center",
            bbox={
                "facecolor": "#d62828" if in_largest else "black",
                "alpha": 0.58,
                "pad": 0.8,
                "edgecolor": "none",
            },
        )

    ax2 = fig.add_subplot(1, 2, 2)
    rs = np.array([f["r_chroma"] for f in patch_feats], dtype=np.float64)
    gs = np.array([f["g_chroma"] for f in patch_feats], dtype=np.float64)

    unique_labels = sorted(set(labels.tolist()))
    cmap = plt.get_cmap("tab20")
    label_to_color = {}
    color_idx = 0
    for lb in unique_labels:
        if lb == -1:
            label_to_color[lb] = "#7f7f7f"
        else:
            label_to_color[lb] = cmap(color_idx % 20)
            color_idx += 1

    for lb in unique_labels:
        m = labels == lb
        name = "noise(-1)" if lb == -1 else f"cluster {lb}"
        z = 4 if lb == largest_label and lb != -1 else 2
        s = 54 if lb == largest_label and lb != -1 else 34
        lw = 1.0 if lb == largest_label and lb != -1 else 0.4
        edge = "black" if lb == largest_label and lb != -1 else "none"
        ax2.scatter(rs[m], gs[m], s=s, c=[label_to_color[lb]], alpha=0.95, label=name, zorder=z,
                    linewidths=lw, edgecolors=edge)

    for i, feat in enumerate(patch_feats):
        ax2.text(
            feat["r_chroma"] + 0.003,
            feat["g_chroma"] + 0.003,
            str(feat["patch_id"]),
            fontsize=7,
        )

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("r chromaticity")
    ax2.set_ylabel("g chromaticity")
    ax2.set_title("DBSCAN on patch mean (r, g)", fontsize=9)
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
    ax2.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_dataset_metrics(rows: Sequence[Dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["image_name"] for r in rows]
    x = np.arange(len(rows), dtype=int)
    n_patches = int(rows[0]["num_patches"])

    area = np.array([r["largest_cluster_area_ratio"] for r in rows], dtype=np.float64)
    conn = np.array([r["largest_connected_ratio"] for r in rows], dtype=np.float64)
    varc = np.array([r["var_cluster"] for r in rows], dtype=np.float64)

    def _plot_one(values: np.ndarray, ylabel: str, title: str, out_name: str, color: str) -> None:
        fig = plt.figure(figsize=(max(10, len(rows) * 0.35), 4), dpi=180)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(x, values, marker="o", linewidth=1.2, markersize=3.8, color=color)
        ax.set_xlabel("selected image index")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=75, ha="right", fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / out_name)
        plt.close(fig)

    _plot_one(
        area,
        ylabel=f"largest cluster area ratio (n/{n_patches})",
        title="Selected images | largest cluster area ratio",
        out_name="metric_largest_cluster_area_ratio.png",
        color="#1d3557",
    )
    _plot_one(
        conn,
        ylabel="largest connected ratio",
        title="Selected images | largest connected ratio in largest cluster",
        out_name="metric_largest_connected_ratio.png",
        color="#2a9d8f",
    )
    _plot_one(
        varc,
        ylabel="var_cluster",
        title="Selected images | color variance in largest cluster",
        out_name="metric_var_cluster.png",
        color="#e76f51",
    )

    fig = plt.figure(figsize=(max(12, len(rows) * 0.42), 10), dpi=180)

    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(x, area, marker="o", linewidth=1.1, markersize=3.5, color="#1d3557")
    ax1.set_ylabel(f"n/{n_patches}")
    ax1.set_title("Selected images | Largest Cluster Area Ratio", fontsize=10)
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    ax2 = fig.add_subplot(3, 1, 2)
    ax2.plot(x, conn, marker="o", linewidth=1.1, markersize=3.5, color="#2a9d8f")
    ax2.set_ylabel("CC / cluster")
    ax2.set_title("Selected images | Largest Connected Ratio", fontsize=10)
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(x, varc, marker="o", linewidth=1.1, markersize=3.5, color="#e76f51")
    ax3.set_ylabel("mean ||c_i-mu||^2")
    ax3.set_title("Selected images | Cluster Color Variance", fontsize=10)
    ax3.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    ax3.set_xlabel("selected image index")
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=75, ha="right", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_dir / "metrics_all_in_one.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract patch rg features and compute DBSCAN-based cluster metrics."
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
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/feature-v2/cluster-metrics-png_simple-blf"),
        help="输出目录。",
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        default=4,
        help="网格大小，默认 4 对应 16 patch。",
    )
    parser.add_argument(
        "--dbscan_eps",
        type=float,
        default=0.03,
        help="DBSCAN eps (rg 空间半径)。",
    )
    parser.add_argument(
        "--dbscan_min_samples",
        type=int,
        default=2,
        help="DBSCAN min_samples。",
    )
    parser.add_argument(
        "--brightness_low_percentile",
        type=float,
        default=20.0,
        help="全图亮度掩码下界百分位，默认 20。",
    )
    parser.add_argument(
        "--brightness_high_percentile",
        type=float,
        default=80.0,
        help="全图亮度掩码上界百分位，默认 80。",
    )
    parser.add_argument(
        "--min_valid_ratio",
        type=float,
        default=0.10,
        help="patch 内有效像素最小占比，达不到则回退到整块均值。",
    )
    parser.add_argument(
        "--min_valid_pixels",
        type=int,
        default=0,
        help="patch 内有效像素最小数量，和 --min_valid_ratio 一起取更严格条件。",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=0,
        help="最多处理图像数；<=0 表示处理全部。",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=0,
        help="随机抽取的图像数量；>0 时生效。若同时给定 --select_names，则优先使用 --select_names。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260313,
        help="随机抽样种子。",
    )
    parser.add_argument(
        "--select_names",
        type=str,
        default="",
        help="按文件名选择图像，逗号分隔，例如: a.png,b.png,c.png",
    )
    args = parser.parse_args()

    if args.grid_size <= 0:
        raise ValueError("--grid_size must be > 0")
    if args.dbscan_eps <= 0:
        raise ValueError("--dbscan_eps must be > 0")
    if args.dbscan_min_samples <= 0:
        raise ValueError("--dbscan_min_samples must be > 0")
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

    selected_mode = "all"
    if args.select_names.strip():
        selected_mode = "explicit_names"
        wanted = [x.strip() for x in args.select_names.split(",") if x.strip()]
        wanted_set = set(wanted)
        picked = [p for p in image_paths if p.name in wanted_set]
        found_set = {p.name for p in picked}
        missing = [name for name in wanted if name not in found_set]
        if missing:
            raise FileNotFoundError(
                f"Some names in --select_names are not found under input_dir: {missing}"
            )
        # 按用户给定顺序重排，便于对齐比较
        name_to_path = {p.name: p for p in picked}
        image_paths = [name_to_path[name] for name in wanted]
    elif args.num_images > 0:
        selected_mode = "random_n"
        n_pick = min(args.num_images, len(image_paths))
        rng = random.Random(args.seed)
        image_paths = rng.sample(image_paths, k=n_pick)
        image_paths = sorted(image_paths, key=lambda p: p.name)
    elif args.max_images > 0:
        selected_mode = "top_n_sorted"
        image_paths = image_paths[: args.max_images]

    if not image_paths:
        raise RuntimeError("No images selected. Please check --select_names/--num_images.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image_dir = args.output_dir / "per_image"
    per_image_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []

    n_total_patches = args.grid_size * args.grid_size
    print(
        "Config:"
        f" grid_size={args.grid_size}"
        f", dbscan_eps={args.dbscan_eps}"
        f", dbscan_min_samples={args.dbscan_min_samples}"
        f", brightness_low_percentile={args.brightness_low_percentile}"
        f", brightness_high_percentile={args.brightness_high_percentile}"
        f", min_valid_ratio={args.min_valid_ratio}"
        f", min_valid_pixels={args.min_valid_pixels}"
    )
    for p in image_paths:
        img = _read_image_lossless(p)
        feats = extract_patch_features(
            img,
            grid_size=args.grid_size,
            brightness_low_percentile=args.brightness_low_percentile,
            brightness_high_percentile=args.brightness_high_percentile,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
        )

        if len(feats) != n_total_patches:
            raise RuntimeError(
                f"Patch count mismatch for {p.name}: got {len(feats)}, expected {n_total_patches}"
            )

        metric = compute_metrics_for_image(
            feats,
            grid_size=args.grid_size,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
        )

        vis_path = per_image_dir / f"{p.stem}_cluster_metrics.png"
        plot_single_image_result(
            image_path=p,
            img=img,
            patch_feats=feats,
            labels=metric["labels"],
            largest_label=metric["largest_label"],
            out_path=vis_path,
            grid_size=args.grid_size,
        )

        row = {
            "image_name": p.name,
            "image_path": str(p),
            "grid_size": int(args.grid_size),
            "num_patches": int(n_total_patches),
            "dbscan_eps": float(args.dbscan_eps),
            "dbscan_min_samples": int(args.dbscan_min_samples),
            "brightness_low_percentile": float(args.brightness_low_percentile),
            "brightness_high_percentile": float(args.brightness_high_percentile),
            "min_valid_ratio": float(args.min_valid_ratio),
            "min_valid_pixels": int(args.min_valid_pixels),
            "largest_label": int(metric["largest_label"]),
            "largest_cluster_patch_count": int(metric["largest_count"]),
            "largest_cluster_area_ratio": float(metric["largest_cluster_area_ratio"]),
            "largest_connected_ratio": float(metric["largest_connected_ratio"]),
            "var_cluster": float(metric["var_cluster"]),
            "largest_patch_ids": " ".join(map(str, metric["largest_patch_ids"])),
            "per_image_vis": str(vis_path),
        }
        rows.append(row)
        print(
            f"[OK] {p.name} | area(n/{n_total_patches})={row['largest_cluster_area_ratio']:.4f} "
            f"| conn={row['largest_connected_ratio']:.4f} | var={row['var_cluster']:.6f}"
        )

    csv_path = args.output_dir / "cluster_metrics.csv"
    json_path = args.output_dir / "cluster_metrics.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    plot_dataset_metrics(rows, args.output_dir)

    print("Done.")
    print(f"Processed images: {len(rows)}")
    print(f"Selection mode: {selected_mode}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Per-image visualizations: {per_image_dir}")
    print(f"Metric charts: {args.output_dir}")


if __name__ == "__main__":
    main()
