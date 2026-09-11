#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 基于feature v2 的补充。feature v2 能够判定每个patch间的相似度，但是不能排除恰好的斑驳色导致的
# 均值相似。因此，用moving window 在 clustered 的 patch 内进行滑动，能够计算出patch内每个点的相似度及连通性。
# 相当于进行一个二次检验。
# 窗口边长取 patch 边长的 1/4 到 1/3
#  - stride = window_size / 2
# Feature：   - local_var_rg = Var(r) + Var(g)   - q75/q90
#             - window_mean_rg
# 新版增加 self-normalized 输出：每个 patch 的 mean metric 均除以该 patch 内对应 metric 的最大值。

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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


def _mean_rg_from_pixels(pixels: np.ndarray) -> np.ndarray:
    rgb_mean = pixels.mean(axis=0)
    s = float(rgb_mean.sum())
    if s <= 0:
        return np.array([0.0, 0.0], dtype=np.float64)
    return np.array([rgb_mean[0] / s, rgb_mean[1] / s], dtype=np.float64)


def _rg_from_pixels(pixels: np.ndarray) -> np.ndarray:
    s = pixels.sum(axis=1, keepdims=True)
    safe = np.where(s > 0.0, s, 1.0)
    rg = pixels[:, :2] / safe
    rg[s[:, 0] <= 0.0] = 0.0
    return rg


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
        pixels = pixels[mask_flat]
    return _mean_rg_from_pixels(pixels)


def extract_patch_features(
    img: np.ndarray,
    grid_size: int = 4,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
) -> Tuple[List[Dict], np.ndarray]:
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
    return feats, global_mask


def _largest_cluster_label(labels: np.ndarray) -> int:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return -1
    counts = Counter(valid.tolist())
    return counts.most_common(1)[0][0]


def _dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    n = points.shape[0]
    if n == 0:
        return np.empty((0,), dtype=int)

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


def _sliding_positions(length: int, window: int, stride: int) -> List[int]:
    if length <= window:
        return [0]
    pos = list(range(0, max(length - window, 0) + 1, stride))
    last = length - window
    if pos[-1] != last:
        pos.append(last)
    return pos


def _window_rg_stats(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Tuple[np.ndarray, float]:
    window = patch[y0:y1, x0:x1, :3]
    window_mask = patch_mask[y0:y1, x0:x1]
    pixels = window.reshape(-1, 3).astype(np.float64)
    mask_flat = window_mask.reshape(-1)
    valid_count = int(mask_flat.sum())
    total_count = int(mask_flat.size)

    if valid_count >= max(min_valid_pixels, int(total_count * min_valid_ratio)):
        pixels = pixels[mask_flat]

    mean_rg = _mean_rg_from_pixels(pixels)
    rg_pixels = _rg_from_pixels(pixels)
    if rg_pixels.shape[0] == 0:
        var_rg = 0.0
    else:
        var_rg = float(np.var(rg_pixels[:, 0]) + np.var(rg_pixels[:, 1]))
    return mean_rg, var_rg


def _mean_relative_to_self_max(values: np.ndarray) -> Tuple[float, float, float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return 0.0, 0.0, 0.0

    mean_val = float(flat.mean())
    max_val = float(flat.max())
    if max_val <= 0.0:
        return mean_val, max_val, 0.0
    return mean_val, max_val, float(mean_val / max_val)


def compute_patch_sliding_metrics(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    window_ratio: float,
    stride_ratio: float,
    min_window_size: int,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Dict:
    ph, pw = patch.shape[:2]
    win_h = max(min_window_size, int(round(ph * window_ratio)))
    win_w = max(min_window_size, int(round(pw * window_ratio)))
    win_h = min(max(1, win_h), ph)
    win_w = min(max(1, win_w), pw)

    stride_h = max(1, int(round(win_h * stride_ratio)))
    stride_w = max(1, int(round(win_w * stride_ratio)))

    y_positions = _sliding_positions(ph, win_h, stride_h)
    x_positions = _sliding_positions(pw, win_w, stride_w)

    mean_grid = np.zeros((len(y_positions), len(x_positions), 2), dtype=np.float64)
    var_grid = np.zeros((len(y_positions), len(x_positions)), dtype=np.float64)

    for gy, y0 in enumerate(y_positions):
        for gx, x0 in enumerate(x_positions):
            y1 = min(y0 + win_h, ph)
            x1 = min(x0 + win_w, pw)
            mean_rg, var_rg = _window_rg_stats(
                patch=patch,
                patch_mask=patch_mask,
                y0=y0,
                y1=y1,
                x0=x0,
                x1=x1,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
            mean_grid[gy, gx] = mean_rg
            var_grid[gy, gx] = var_rg

    flat_means = mean_grid.reshape(-1, 2)
    global_mean = flat_means.mean(axis=0)
    mean_spread_values = np.sum((flat_means - global_mean) ** 2, axis=1)
    window_var_mean_raw, window_var_max, window_var_mean_self_norm = _mean_relative_to_self_max(
        var_grid
    )
    (
        window_mean_spread_raw,
        window_mean_spread_max,
        window_mean_spread_self_norm,
    ) = _mean_relative_to_self_max(mean_spread_values)

    neighbor_diffs: List[float] = []
    h_grid, w_grid = var_grid.shape
    for gy in range(h_grid):
        for gx in range(w_grid):
            if gx + 1 < w_grid:
                d = mean_grid[gy, gx] - mean_grid[gy, gx + 1]
                neighbor_diffs.append(float(np.sum(d ** 2)))
            if gy + 1 < h_grid:
                d = mean_grid[gy, gx] - mean_grid[gy + 1, gx]
                neighbor_diffs.append(float(np.sum(d ** 2)))
    (
        spatial_local_spread_raw,
        spatial_local_spread_max,
        spatial_local_spread_self_norm,
    ) = _mean_relative_to_self_max(np.asarray(neighbor_diffs, dtype=np.float64))

    return {
        "window_h": int(win_h),
        "window_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "n_windows": int(flat_means.shape[0]),
        "window_var_mean_raw": float(window_var_mean_raw),
        "window_var_max": float(window_var_max),
        "window_var_mean_self_norm": float(window_var_mean_self_norm),
        "window_mean_spread_raw": float(window_mean_spread_raw),
        "window_mean_spread_max": float(window_mean_spread_max),
        "window_mean_spread_self_norm": float(window_mean_spread_self_norm),
        "spatial_local_spread_raw": float(spatial_local_spread_raw),
        "spatial_local_spread_max": float(spatial_local_spread_max),
        "spatial_local_spread_self_norm": float(spatial_local_spread_self_norm),
    }


def compute_metrics_for_image(
    img: np.ndarray,
    global_mask: np.ndarray,
    patch_feats: Sequence[Dict],
    grid_size: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
    window_ratio: float,
    stride_ratio: float,
    min_window_size: int,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Dict:
    pts = np.array([[f["r_chroma"], f["g_chroma"]] for f in patch_feats], dtype=np.float64)
    labels = _dbscan_labels(pts, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_label = _largest_cluster_label(labels)
    n_total = int(pts.shape[0])

    patch_metrics: Dict[int, Dict] = {}
    largest_patch_ids: List[int] = []

    if largest_label < 0:
        largest_count = 0
        largest_cluster_area_ratio = 0.0
        largest_connected_ratio = 0.0
        var_cluster = 0.0
        image_window_var_mean_raw = 0.0
        image_window_mean_spread_raw = 0.0
        image_spatial_local_spread_raw = 0.0
        image_window_var_mean_self_norm = 0.0
        image_window_mean_spread_self_norm = 0.0
        image_spatial_local_spread_self_norm = 0.0
    else:
        idx = np.where(labels == largest_label)[0]
        largest_count = int(idx.size)
        largest_cluster_area_ratio = float(largest_count / max(n_total, 1))
        cluster_pts = pts[idx]
        mu = cluster_pts.mean(axis=0)
        var_cluster = float(np.mean(np.sum((cluster_pts - mu) ** 2, axis=1)))

        cluster_mask = np.zeros((grid_size, grid_size), dtype=bool)
        patch_metric_rows: List[Dict] = []
        for i in idx:
            feat = patch_feats[i]
            largest_patch_ids.append(int(feat["patch_id"]))
            gr = int(feat["grid_row"])
            gc = int(feat["grid_col"])
            cluster_mask[gr, gc] = True

            x0, y0, x1, y1 = feat["bbox"]
            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            pm = compute_patch_sliding_metrics(
                patch=patch,
                patch_mask=patch_mask,
                window_ratio=window_ratio,
                stride_ratio=stride_ratio,
                min_window_size=min_window_size,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
            pm.update(
                {
                    "patch_id": int(feat["patch_id"]),
                    "grid_row": gr,
                    "grid_col": gc,
                    "bbox": [int(x0), int(y0), int(x1), int(y1)],
                }
            )
            patch_metrics[int(feat["patch_id"])] = pm
            patch_metric_rows.append(pm)

        largest_cc = _largest_connected_component_size(cluster_mask)
        largest_connected_ratio = float(largest_cc / max(largest_count, 1))

        image_window_var_mean_raw = float(
            np.mean([x["window_var_mean_raw"] for x in patch_metric_rows])
        )
        image_window_mean_spread_raw = float(
            np.mean([x["window_mean_spread_raw"] for x in patch_metric_rows])
        )
        image_spatial_local_spread_raw = float(
            np.mean([x["spatial_local_spread_raw"] for x in patch_metric_rows])
        )
        image_window_var_mean_self_norm = float(
            np.mean([x["window_var_mean_self_norm"] for x in patch_metric_rows])
        )
        image_window_mean_spread_self_norm = float(
            np.mean([x["window_mean_spread_self_norm"] for x in patch_metric_rows])
        )
        image_spatial_local_spread_self_norm = float(
            np.mean([x["spatial_local_spread_self_norm"] for x in patch_metric_rows])
        )

    return {
        "labels": labels,
        "largest_label": int(largest_label),
        "largest_count": int(largest_count),
        "largest_patch_ids": largest_patch_ids,
        "largest_cluster_area_ratio": float(largest_cluster_area_ratio),
        "largest_connected_ratio": float(largest_connected_ratio),
        "var_cluster": float(var_cluster),
        "patch_metrics": patch_metrics,
        "window_var_mean_raw": float(image_window_var_mean_raw),
        "window_mean_spread_raw": float(image_window_mean_spread_raw),
        "spatial_local_spread_raw": float(image_spatial_local_spread_raw),
        "window_var_mean_self_norm": float(image_window_var_mean_self_norm),
        "window_mean_spread_self_norm": float(image_window_mean_spread_self_norm),
        "spatial_local_spread_self_norm": float(image_spatial_local_spread_self_norm),
    }


def _metric_grid(
    patch_feats: Sequence[Dict],
    patch_metrics: Dict[int, Dict],
    grid_size: int,
    key: str,
) -> np.ndarray:
    grid = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    for feat in patch_feats:
        patch_id = int(feat["patch_id"])
        if patch_id not in patch_metrics:
            continue
        gr = int(feat["grid_row"])
        gc = int(feat["grid_col"])
        grid[gr, gc] = float(patch_metrics[patch_id][key])
    return grid


def _plot_metric_heatmap(ax, grid: np.ndarray, title: str, cmap: str) -> None:
    import matplotlib.pyplot as plt

    masked = np.ma.masked_invalid(grid)
    if masked.count() == 0:
        ax.axis("off")
        ax.set_title(f"{title}\n(no largest-cluster patch)", fontsize=8)
        return

    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    ax.set_xlabel("grid col")
    ax.set_ylabel("grid row")
    ax.set_xticklabels(range(grid.shape[1]), fontsize=7)
    ax.set_yticklabels(range(grid.shape[0]), fontsize=7)

    for gy in range(grid.shape[0]):
        for gx in range(grid.shape[1]):
            if np.isnan(grid[gy, gx]):
                ax.text(gx, gy, "-", ha="center", va="center", fontsize=7, color="black")
            else:
                ax.text(
                    gx,
                    gy,
                    f"{grid[gy, gx]:.4f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_single_image_result(
    image_path: Path,
    img: np.ndarray,
    patch_feats: Sequence[Dict],
    labels: np.ndarray,
    largest_label: int,
    patch_metrics: Dict[int, Dict],
    out_path: Path,
    grid_size: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)

    fig = plt.figure(figsize=(22, 8), dpi=160)

    ax1 = fig.add_subplot(2, 3, 1)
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

    ax2 = fig.add_subplot(2, 3, 2)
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
        ax2.scatter(
            rs[m],
            gs[m],
            s=s,
            c=[label_to_color[lb]],
            alpha=0.95,
            label=name,
            zorder=z,
            linewidths=lw,
            edgecolors=edge,
        )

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

    _plot_metric_heatmap(
        fig.add_subplot(2, 3, 3),
        _metric_grid(patch_feats, patch_metrics, grid_size, "window_var_mean_self_norm"),
        title="Largest-cluster patch metric | norm mean window var",
        cmap="viridis",
    )
    _plot_metric_heatmap(
        fig.add_subplot(2, 3, 4),
        _metric_grid(patch_feats, patch_metrics, grid_size, "window_mean_spread_self_norm"),
        title="Largest-cluster patch metric | norm window mean spread",
        cmap="magma",
    )
    _plot_metric_heatmap(
        fig.add_subplot(2, 3, 5),
        _metric_grid(patch_feats, patch_metrics, grid_size, "spatial_local_spread_self_norm"),
        title="Largest-cluster patch metric | norm spatial local spread",
        cmap="cividis",
    )

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    lines = [
        f"largest_label = {largest_label}",
        f"largest_patch_count = {len(patch_metrics)}",
    ]
    if patch_metrics:
        sample = next(iter(patch_metrics.values()))
        lines.extend(
            [
                f"window = {sample['window_h']}x{sample['window_w']}",
                f"stride = {sample['stride_h']}x{sample['stride_w']}",
                f"n_windows_per_patch = {sample['n_windows']}",
                "shown metric = mean / own max",
            ]
        )
    ax6.text(0.02, 0.96, "\n".join(lines), va="top", ha="left", fontsize=10)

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

    metric_specs = [
        (
            "window_var_mean_self_norm",
            "norm mean window var (mean / own max)",
            "dataset_window_var_mean_self_norm.png",
            "#1d3557",
        ),
        (
            "window_mean_spread_self_norm",
            "norm window mean spread (mean / own max)",
            "dataset_window_mean_spread_self_norm.png",
            "#2a9d8f",
        ),
        (
            "spatial_local_spread_self_norm",
            "norm spatial local spread (mean / own max)",
            "dataset_spatial_local_spread_self_norm.png",
            "#e76f51",
        ),
    ]

    for key, ylabel, out_name, color in metric_specs:
        values = np.array([r[key] for r in rows], dtype=np.float64)
        fig = plt.figure(figsize=(max(10, len(rows) * 0.35), 4), dpi=180)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(x, values, marker="o", linewidth=1.2, markersize=3.8, color=color)
        ax.set_xlabel("selected image index")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Selected images | {ylabel}", fontsize=10)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=75, ha="right", fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / out_name)
        plt.close(fig)

    fig = plt.figure(figsize=(max(12, len(rows) * 0.42), 10), dpi=180)
    for idx, (key, ylabel, _, color) in enumerate(metric_specs, start=1):
        values = np.array([r[key] for r in rows], dtype=np.float64)
        ax = fig.add_subplot(3, 1, idx)
        ax.plot(x, values, marker="o", linewidth=1.1, markersize=3.5, color=color)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Selected images | {ylabel}", fontsize=10)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
        if idx == len(metric_specs):
            ax.set_xlabel("selected image index")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=75, ha="right", fontsize=7)
        else:
            ax.set_xticks(x)
            ax.set_xticklabels([])

    fig.tight_layout()
    fig.savefig(out_dir / "dataset_sliding_metrics_all_in_one_self_norm.png")
    plt.close(fig)
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch clustering + sliding-window secondary verification on largest-cluster patches with self-normalized outputs."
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
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/feature-v3/sliding-patch-metrics-self-normalized"
        ),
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
        default=5.0,
        help="全图亮度掩码下界百分位，默认 20。",
    )
    parser.add_argument(
        "--brightness_high_percentile",
        type=float,
        default=95.0,
        help="全图亮度掩码上界百分位，默认 80。",
    )
    parser.add_argument(
        "--min_valid_ratio",
        type=float,
        default=0.10,
        help="patch/window 内有效像素最小占比，达不到则回退到整块均值。",
    )
    parser.add_argument(
        "--min_valid_pixels",
        type=int,
        default=0,
        help="patch/window 内有效像素最小数量，和 --min_valid_ratio 一起取更严格条件。",
    )
    parser.add_argument(
        "--window_ratio",
        type=float,
        default=0.25,
        help="滑窗边长占 patch 边长比例，默认 0.25。",
    )
    parser.add_argument(
        "--stride_ratio",
        type=float,
        default=0.50,
        help="滑窗步长占滑窗边长比例，默认 0.50。",
    )
    parser.add_argument(
        "--min_window_size",
        type=int,
        default=4,
        help="滑窗最小边长。",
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
        default=20260318,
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
    if not (0.0 < args.window_ratio <= 1.0):
        raise ValueError("--window_ratio must be in (0, 1]")
    if args.stride_ratio <= 0:
        raise ValueError("--stride_ratio must be > 0")
    if args.min_window_size <= 0:
        raise ValueError("--min_window_size must be > 0")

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
        f", window_ratio={args.window_ratio}"
        f", stride_ratio={args.stride_ratio}"
        f", min_window_size={args.min_window_size}"
    )

    patch_metric_dump: List[Dict] = []
    for p in image_paths:
        img = _read_image_lossless(p)
        feats, global_mask = extract_patch_features(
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
            img=img,
            global_mask=global_mask,
            patch_feats=feats,
            grid_size=args.grid_size,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            window_ratio=args.window_ratio,
            stride_ratio=args.stride_ratio,
            min_window_size=args.min_window_size,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
        )

        vis_path = per_image_dir / f"{p.stem}_sliding_patch_metrics_self_norm.png"
        plot_single_image_result(
            image_path=p,
            img=img,
            patch_feats=feats,
            labels=metric["labels"],
            largest_label=metric["largest_label"],
            patch_metrics=metric["patch_metrics"],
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
            "window_ratio": float(args.window_ratio),
            "stride_ratio": float(args.stride_ratio),
            "min_window_size": int(args.min_window_size),
            "largest_label": int(metric["largest_label"]),
            "largest_cluster_patch_count": int(metric["largest_count"]),
            "largest_cluster_area_ratio": float(metric["largest_cluster_area_ratio"]),
            "largest_connected_ratio": float(metric["largest_connected_ratio"]),
            "var_cluster": float(metric["var_cluster"]),
            "largest_patch_ids": " ".join(map(str, metric["largest_patch_ids"])),
            "window_var_mean_raw": float(metric["window_var_mean_raw"]),
            "window_var_mean_self_norm": float(metric["window_var_mean_self_norm"]),
            "window_mean_spread_raw": float(metric["window_mean_spread_raw"]),
            "window_mean_spread_self_norm": float(metric["window_mean_spread_self_norm"]),
            "spatial_local_spread_raw": float(metric["spatial_local_spread_raw"]),
            "spatial_local_spread_self_norm": float(metric["spatial_local_spread_self_norm"]),
            "per_image_vis": str(vis_path),
        }
        rows.append(row)

        for patch_id, pm in metric["patch_metrics"].items():
            patch_metric_dump.append(
                {
                    "image_name": p.name,
                    "image_path": str(p),
                    "patch_id": int(patch_id),
                    "grid_row": int(pm["grid_row"]),
                    "grid_col": int(pm["grid_col"]),
                    "window_h": int(pm["window_h"]),
                    "window_w": int(pm["window_w"]),
                    "stride_h": int(pm["stride_h"]),
                    "stride_w": int(pm["stride_w"]),
                    "n_windows": int(pm["n_windows"]),
                    "window_var_mean_raw": float(pm["window_var_mean_raw"]),
                    "window_var_max": float(pm["window_var_max"]),
                    "window_var_mean_self_norm": float(pm["window_var_mean_self_norm"]),
                    "window_mean_spread_raw": float(pm["window_mean_spread_raw"]),
                    "window_mean_spread_max": float(pm["window_mean_spread_max"]),
                    "window_mean_spread_self_norm": float(pm["window_mean_spread_self_norm"]),
                    "spatial_local_spread_raw": float(pm["spatial_local_spread_raw"]),
                    "spatial_local_spread_max": float(pm["spatial_local_spread_max"]),
                    "spatial_local_spread_self_norm": float(pm["spatial_local_spread_self_norm"]),
                }
            )

        print(
            f"[OK] {p.name} | largest_cluster_area={row['largest_cluster_area_ratio']:.4f}"
            f" | window_var_mean_self_norm={row['window_var_mean_self_norm']:.6f}"
            f" | window_mean_spread_self_norm={row['window_mean_spread_self_norm']:.6f}"
            f" | spatial_local_spread_self_norm={row['spatial_local_spread_self_norm']:.6f}"
        )

    csv_path = args.output_dir / "sliding_patch_metrics.csv"
    json_path = args.output_dir / "sliding_patch_metrics.json"
    patch_csv_path = args.output_dir / "largest_cluster_patch_metrics.csv"
    patch_json_path = args.output_dir / "largest_cluster_patch_metrics.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    if patch_metric_dump:
        with open(patch_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(patch_metric_dump[0].keys()))
            writer.writeheader()
            writer.writerows(patch_metric_dump)
        with open(patch_json_path, "w", encoding="utf-8") as f:
            json.dump(patch_metric_dump, f, ensure_ascii=False, indent=2)

    plot_dataset_metrics(rows, args.output_dir)

    print("Done.")
    print(f"Processed images: {len(rows)}")
    print(f"Selection mode: {selected_mode}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    if patch_metric_dump:
        print(f"Patch CSV: {patch_csv_path}")
        print(f"Patch JSON: {patch_json_path}")
    print(f"Per-image visualizations: {per_image_dir}")
    print(f"Metric charts: {args.output_dir}")


if __name__ == "__main__":
    main()
