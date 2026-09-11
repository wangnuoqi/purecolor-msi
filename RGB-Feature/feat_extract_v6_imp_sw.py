#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class PatchFeature:
    patch_id: int
    grid_row: int
    grid_col: int
    bbox: Tuple[int, int, int, int]  # x0, y0, x1, y1
    area: int
    mean_rg: np.ndarray  # [2]
    median_rg: np.ndarray  # [2]


def _read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] >= 4:
        img = img[..., :3]
    return img


def _sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win > length:
        return np.asarray([0], dtype=int)

    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def _global_mid_brightness_mask(
    img: np.ndarray,
    low_percentile: float = 5.0,
    high_percentile: float = 95.0,
) -> np.ndarray:
    img_f = img.astype(np.float64, copy=False)
    s = img_f.sum(axis=-1)
    s_low = float(np.percentile(s, low_percentile))
    s_high = float(np.percentile(s, high_percentile))
    return (s >= s_low) & (s <= s_high)


def _rg_from_pixels(pixels_rgb: np.ndarray) -> np.ndarray:
    if pixels_rgb.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    sums = pixels_rgb.sum(axis=1, keepdims=True)
    safe = np.where(sums > 0.0, sums, 1.0)
    rg = pixels_rgb[:, :2] / safe
    rg[sums[:, 0] <= 0.0] = 0.0
    return rg


def _patch_rg_mean_median(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Tuple[np.ndarray, np.ndarray]:
    pixels = patch.reshape(-1, 3).astype(np.float64)
    mask_flat = patch_mask.reshape(-1)

    valid_count = int(mask_flat.sum())
    total_count = int(mask_flat.size)
    min_need = max(min_valid_pixels, int(total_count * min_valid_ratio))

    if valid_count >= min_need:
        pixels = pixels[mask_flat]

    rg = _rg_from_pixels(pixels)
    if rg.shape[0] == 0:
        zero = np.array([0.0, 0.0], dtype=np.float64)
        return zero, zero

    return rg.mean(axis=0), np.median(rg, axis=0)


def extract_patch_features_sliding(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
) -> Tuple[List[PatchFeature], Tuple[int, int]]:
    h, w = img.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)

    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    feats: List[PatchFeature] = []
    grid_h = int(ys.size)
    grid_w = int(xs.size)
    for gy, y0 in enumerate(ys.tolist()):
        y1 = y0 + win_h
        for gx, x0 in enumerate(xs.tolist()):
            x1 = x0 + win_w
            patch_id = gy * grid_w + gx

            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            mean_rg, median_rg = _patch_rg_mean_median(
                patch=patch,
                patch_mask=patch_mask,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )

            feats.append(
                PatchFeature(
                    patch_id=patch_id,
                    grid_row=gy,
                    grid_col=gx,
                    bbox=(x0, y0, x1, y1),
                    area=int((y1 - y0) * (x1 - x0)),
                    mean_rg=mean_rg,
                    median_rg=median_rg,
                )
            )

    return feats, (grid_h, grid_w)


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


def _connected_components_from_adjacency(adj: np.ndarray) -> List[np.ndarray]:
    n = adj.shape[0]
    if n == 0:
        return []

    visited = np.zeros(n, dtype=bool)
    components: List[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.where(adj[u])[0]
            for v in nbrs.tolist():
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        components.append(np.asarray(comp, dtype=int))
    return components


def _complete_linkage_labels(
    points: np.ndarray,
    dist_threshold: float,
    min_cluster_size: int,
) -> np.ndarray:
    n = points.shape[0]
    if n == 0:
        return np.empty((0,), dtype=int)

    dmat = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2).astype(np.float64, copy=False)
    active = np.ones(n, dtype=bool)
    members: List[List[int]] = [[i] for i in range(n)]

    while True:
        best_dist = np.inf
        best_i, best_j = -1, -1
        active_ids = np.where(active)[0]
        if active_ids.size <= 1:
            break

        for ii in range(active_ids.size):
            i = int(active_ids[ii])
            for jj in range(ii + 1, active_ids.size):
                j = int(active_ids[jj])
                dij = float(dmat[i, j])
                if dij < best_dist:
                    best_dist = dij
                    best_i, best_j = i, j

        if best_i < 0 or best_j < 0 or best_dist > dist_threshold:
            break

        members[best_i].extend(members[best_j])
        members[best_j] = []
        active[best_j] = False

        for k in active_ids.tolist():
            if k == best_i or k == best_j or not active[k]:
                continue
            new_dist = max(float(dmat[best_i, k]), float(dmat[best_j, k]))
            dmat[best_i, k] = new_dist
            dmat[k, best_i] = new_dist

    labels = np.full(n, -1, dtype=int)
    cluster_id = 0
    for i in np.where(active)[0].tolist():
        if len(members[i]) < min_cluster_size:
            continue
        labels[np.asarray(members[i], dtype=int)] = cluster_id
        cluster_id += 1
    return labels


def _refine_dbscan_labels_by_chain_filter(
    points: np.ndarray,
    dbscan_labels: np.ndarray,
    chain_eps: float,
    refined_min_cluster_size: int,
    component_max_diameter: float = 0.0,
) -> Tuple[np.ndarray, int]:
    n = points.shape[0]
    out = np.full(n, -1, dtype=int)
    next_label = 0

    cluster_ids = np.unique(dbscan_labels[dbscan_labels >= 0])
    for cid in cluster_ids.tolist():
        idx = np.where(dbscan_labels == cid)[0]
        if idx.size == 0:
            continue

        pts = points[idx]
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        adjacency = dmat <= chain_eps
        components = _connected_components_from_adjacency(adjacency)

        for comp_local in components:
            comp_idx = idx[comp_local]
            if comp_idx.size < refined_min_cluster_size:
                continue
            comp_pts = points[comp_idx]

            if component_max_diameter <= 0.0:
                out[comp_idx] = next_label
                next_label += 1
                continue

            comp_dmat = np.linalg.norm(comp_pts[:, None, :] - comp_pts[None, :, :], axis=2)
            if float(np.max(comp_dmat)) <= component_max_diameter:
                out[comp_idx] = next_label
                next_label += 1
                continue

            # If the component is too wide, split it further instead of dropping it.
            split_labels = _complete_linkage_labels(
                points=comp_pts,
                dist_threshold=component_max_diameter,
                min_cluster_size=refined_min_cluster_size,
            )
            for sid in np.unique(split_labels[split_labels >= 0]).tolist():
                sub_local = np.where(split_labels == sid)[0]
                sub_idx = comp_idx[sub_local]
                out[sub_idx] = next_label
                next_label += 1

    return out, int(next_label)


def _largest_cluster_indices(labels: np.ndarray) -> np.ndarray:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0,), dtype=int)
    largest_label = Counter(valid.tolist()).most_common(1)[0][0]
    return np.where(labels == largest_label)[0]


def _max_pairwise_distance(points: np.ndarray) -> float:
    if points.shape[0] <= 1:
        return 0.0
    dmat = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    return float(np.max(dmat))


def _drop_farthest_points_until_diameter_ok(
    points: np.ndarray,
    min_cluster_size: int,
    max_diameter: float,
) -> np.ndarray:
    if points.shape[0] == 0:
        return np.empty((0,), dtype=int)
    if max_diameter <= 0.0:
        return np.arange(points.shape[0], dtype=int)

    active = np.ones(points.shape[0], dtype=bool)
    while True:
        active_idx = np.where(active)[0]
        if active_idx.size == 0:
            return active_idx
        if active_idx.size < min_cluster_size:
            return np.empty((0,), dtype=int)

        active_points = points[active_idx]
        dmat = np.linalg.norm(active_points[:, None, :] - active_points[None, :, :], axis=2)
        farthest_flat = int(np.argmax(dmat))
        i_local, j_local = np.unravel_index(farthest_flat, dmat.shape)
        max_dist = float(dmat[i_local, j_local])
        if max_dist <= max_diameter:
            return active_idx

        if active_idx.size - 2 < min_cluster_size:
            return np.empty((0,), dtype=int)

        active[active_idx[i_local]] = False
        active[active_idx[j_local]] = False


def _largest_connected_area_on_grid(
    selected_patch_ids: Sequence[int],
    patch_areas: np.ndarray,
    grid_h: int,
    grid_w: int,
) -> int:
    if not selected_patch_ids:
        return 0

    mask = np.zeros((grid_h, grid_w), dtype=bool)
    for pid in selected_patch_ids:
        gy = pid // grid_w
        gx = pid % grid_w
        if 0 <= gy < grid_h and 0 <= gx < grid_w:
            mask[gy, gx] = True

    visited = np.zeros_like(mask, dtype=bool)
    best_area = 0

    for y in range(grid_h):
        for x in range(grid_w):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            area = 0
            while stack:
                cy, cx = stack.pop()
                pid = cy * grid_w + cx
                area += int(patch_areas[pid])

                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < grid_h and 0 <= nx < grid_w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            best_area = max(best_area, area)

    return best_area


def compute_moduleA_metrics(
    patch_feats: Sequence[PatchFeature],
    grid_h: int,
    grid_w: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
    chain_eps: float,
    refined_min_cluster_size: int,
    component_max_diameter: float,
    max_cluster_diameter: float,
) -> Dict:
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)
    patch_areas = np.asarray([x.area for x in patch_feats], dtype=np.int64)

    labels_mean_raw = _dbscan_labels(mean_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    labels_median_raw = _dbscan_labels(median_points, eps=dbscan_eps, min_samples=dbscan_min_samples)

    labels_mean, n_mean_refined = _refine_dbscan_labels_by_chain_filter(
        points=mean_points,
        dbscan_labels=labels_mean_raw,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
    )
    labels_median, n_median_refined = _refine_dbscan_labels_by_chain_filter(
        points=median_points,
        dbscan_labels=labels_median_raw,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
    )

    idx_mean = _largest_cluster_indices(labels_mean)
    idx_median = _largest_cluster_indices(labels_median)
    idx_mean_raw = _largest_cluster_indices(labels_mean_raw)
    idx_median_raw = _largest_cluster_indices(labels_median_raw)

    max_dist_mean = 0.0
    max_dist_median = 0.0

    if idx_mean.size:
        keep_local = _drop_farthest_points_until_diameter_ok(
            points=mean_points[idx_mean],
            min_cluster_size=refined_min_cluster_size,
            max_diameter=max_cluster_diameter,
        )
        idx_mean = idx_mean[keep_local]
        max_dist_mean = _max_pairwise_distance(mean_points[idx_mean]) if idx_mean.size else 0.0

    if idx_median.size:
        keep_local = _drop_farthest_points_until_diameter_ok(
            points=median_points[idx_median],
            min_cluster_size=refined_min_cluster_size,
            max_diameter=max_cluster_diameter,
        )
        idx_median = idx_median[keep_local]
        max_dist_median = _max_pairwise_distance(median_points[idx_median]) if idx_median.size else 0.0

    set_mean = set(idx_mean.tolist())
    set_median = set(idx_median.tolist())
    union_idx = sorted(set_mean & set_median)

    set_mean_raw = set(idx_mean_raw.tolist())
    set_median_raw = set(idx_median_raw.tolist())
    union_idx_raw = sorted(set_mean_raw & set_median_raw)

    total_area = int(patch_areas.sum())
    union_area = int(patch_areas[np.asarray(union_idx, dtype=int)].sum()) if union_idx else 0
    union_area_raw = int(patch_areas[np.asarray(union_idx_raw, dtype=int)].sum()) if union_idx_raw else 0
    largest_union_cc_area = _largest_connected_area_on_grid(
        selected_patch_ids=union_idx,
        patch_areas=patch_areas,
        grid_h=grid_h,
        grid_w=grid_w,
    )

    return {
        "total_patch_count": int(len(patch_feats)),
        "raw_largest_count_mean": int(idx_mean_raw.size),
        "raw_largest_count_median": int(idx_median_raw.size),
        "refined_cluster_count_mean": int(n_mean_refined),
        "refined_cluster_count_median": int(n_median_refined),
        "largest_count_mean": int(idx_mean.size),
        "largest_count_median": int(idx_median.size),
        "largest_cluster_max_diameter_mean": float(max_dist_mean),
        "largest_cluster_max_diameter_median": float(max_dist_median),
        "union_count": int(len(union_idx)),
        "union_patch_ids": union_idx,
        "union_area_ratio": float(union_area / max(total_area, 1)),
        "raw_union_area_ratio": float(union_area_raw / max(total_area, 1)),
        "largest_union_cluster_area_ratio": float(largest_union_cc_area / max(total_area, 1)),
    }


def process_single_image(
    image_path: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
    dbscan_eps: float = 0.005,
    dbscan_min_samples: int = 2,
    chain_eps: float = 0.003,
    refined_min_cluster_size: int = 2,
    component_max_diameter: float = 0.0,
    max_cluster_diameter: float = 0.009,
) -> Dict:
    img = _read_image_lossless(image_path)
    patch_feats, grid_shape = extract_patch_features_sliding(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )

    grid_h, grid_w = grid_shape
    metrics = compute_moduleA_metrics(
        patch_feats=patch_feats,
        grid_h=grid_h,
        grid_w=grid_w,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
        max_cluster_diameter=max_cluster_diameter,
    )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "grid_h": int(grid_h),
        "grid_w": int(grid_w),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "chain_eps": float(chain_eps),
        "refined_min_cluster_size": int(refined_min_cluster_size),
        "component_max_diameter": float(component_max_diameter),
        "max_cluster_diameter": float(max_cluster_diameter),
        **metrics,
    }


def _collect_images(
    path: Path,
    max_images: int = 0,
    random_sample: int = 0,
    sample_seed: int = 20260326,
) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []

    paths = sorted([p for p in path.rglob("*") if p.suffix.lower() in IMG_SUFFIXES])
    if max_images > 0:
        return paths[:max_images]
    if random_sample > 0:
        n_pick = min(random_sample, len(paths))
        rng = random.Random(sample_seed)
        sampled = rng.sample(paths, k=n_pick)
        return sorted(sampled, key=lambda p: p.name)
    return paths


def _plot_ratio_histogram(
    ratios: np.ndarray,
    out_path: Path,
    bins: int = 40,
    title: str = "Largest Union Cluster Area Ratio Histogram",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.5, 4.8), dpi=180)
    ax = fig.add_subplot(1, 1, 1)

    hist_bins = np.linspace(0.0, 1.0, max(2, bins) + 1)
    ax.hist(ratios, bins=hist_bins, color="#355070", alpha=0.9, edgecolor="white")
    ax.axvline(float(np.mean(ratios)), color="#d62828", linestyle="--", linewidth=1.6, label="mean")
    ax.axvline(float(np.percentile(ratios, 50)), color="#2a9d8f", linestyle="--", linewidth=1.6, label="p50")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("largest_union_cluster_area_ratio")
    ax.set_ylabel("image count")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ModuleV6 (sliding window): split image into windows, apply 5%-95% brightness mask, "
            "first cluster window mean/median rg with DBSCAN, then apply intra-cluster chain filter "
            "by edge threshold to break chaining, and use union windows as single-color to "
            "report largest connected union cluster area ratio."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Single image path or directory containing images.",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/moduleV6_imp_sw_results.json"
        ),
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/moduleV6_imp_sw_results.csv"
        ),
    )
    parser.add_argument(
        "--output_hist",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/V6_imp_sw_union_area_ratio_hist.png"
        ),
        help="Histogram output path for union_area_ratio (after diameter pruning).",
    )
    parser.add_argument(
        "--output_hist_stage1",
        type=Path,
        default=None,
        help="Optional histogram output path for stage1 (raw DBSCAN) union_area_ratio.",
    )
    parser.add_argument(
        "--hist_bins",
        type=int,
        default=40,
        help="Number of bins for histogram.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=0,
        help="Use first N images from input dir (<=0 means all).",
    )
    parser.add_argument(
        "--random_sample",
        type=int,
        default=0,
        help="Randomly sample N images from input dir (only when --max_images<=0).",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260326,
        help="Random seed for --random_sample.",
    )
    # Sliding window defaults for 64x48 images.
    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)

    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)

    parser.add_argument("--dbscan_eps", type=float, default=0.005)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument(
        "--chain_eps",
        type=float,
        default=0.0045,
        help="Intra-cluster edge threshold for chain filtering (usually <= dbscan_eps).",
    )
    parser.add_argument(
        "--refined_min_cluster_size",
        type=int,
        default=2,
        help="Minimum size for refined sub-clusters after chain filtering.",
    )
    parser.add_argument(
        "--component_max_diameter",
        type=float,
        default=0,
        help=(
            "Optional max diameter for refined sub-clusters (<=0 disables). "
            "If exceeded, the component is split by complete-linkage at this threshold."
        ),
    )
    parser.add_argument(
        "--max_cluster_diameter",
        type=float,
        default=0.007,
        help="Max diameter allowed within the refined largest cluster (drop farthest points until ok).",
    )

    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h/--win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h/--stride_w must be > 0")
    if args.dbscan_eps <= 0:
        raise ValueError("--dbscan_eps must be > 0")
    if args.dbscan_min_samples <= 0:
        raise ValueError("--dbscan_min_samples must be > 0")
    if args.chain_eps <= 0:
        raise ValueError("--chain_eps must be > 0")
    if args.refined_min_cluster_size <= 0:
        raise ValueError("--refined_min_cluster_size must be > 0")
    if args.component_max_diameter < 0:
        raise ValueError("--component_max_diameter must be >= 0")
    if args.max_cluster_diameter < 0:
        raise ValueError("--max_cluster_diameter must be >= 0")
    if args.chain_eps > args.dbscan_eps:
        print("[Warn] --chain_eps > --dbscan_eps, chain filtering will be very weak.")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")
    if args.hist_bins <= 0:
        raise ValueError("--hist_bins must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")

    paths = _collect_images(
        path=args.input,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    if not paths:
        raise RuntimeError(f"No images found under {args.input}")

    rows: List[Dict] = []
    for i, p in enumerate(paths, start=1):
        row = process_single_image(
            image_path=p,
            win_h=args.win_h,
            win_w=args.win_w,
            stride_h=args.stride_h,
            stride_w=args.stride_w,
            brightness_low_percentile=args.brightness_low_percentile,
            brightness_high_percentile=args.brightness_high_percentile,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            chain_eps=args.chain_eps,
            refined_min_cluster_size=args.refined_min_cluster_size,
            component_max_diameter=args.component_max_diameter,
            max_cluster_diameter=args.max_cluster_diameter,
        )
        rows.append(row)

        if i % 100 == 0 or i == len(paths):
            print(f"processed {i}/{len(paths)}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_hist.parent.mkdir(parents=True, exist_ok=True)
    if args.output_hist_stage1 is not None:
        args.output_hist_stage1.parent.mkdir(parents=True, exist_ok=True)

    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "image_name",
        "image_path",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "grid_h",
        "grid_w",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "dbscan_eps",
        "dbscan_min_samples",
        "chain_eps",
        "refined_min_cluster_size",
        "component_max_diameter",
        "max_cluster_diameter",
        "total_patch_count",
        "raw_largest_count_mean",
        "raw_largest_count_median",
        "refined_cluster_count_mean",
        "refined_cluster_count_median",
        "largest_count_mean",
        "largest_count_median",
        "largest_cluster_max_diameter_mean",
        "largest_cluster_max_diameter_median",
        "union_count",
        "union_area_ratio",
        "largest_union_cluster_area_ratio",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_keys})

    ratio_vals = np.asarray([r["union_area_ratio"] for r in rows], dtype=np.float64)
    _plot_ratio_histogram(
        ratios=ratio_vals,
        out_path=args.output_hist,
        bins=args.hist_bins,
        title="Dataset Histogram: Union Area Ratio (after diameter pruning)",
    )
    if args.output_hist_stage1 is not None:
        stage1_vals = np.asarray([r["raw_union_area_ratio"] for r in rows], dtype=np.float64)
        _plot_ratio_histogram(
            ratios=stage1_vals,
            out_path=args.output_hist_stage1,
            bins=args.hist_bins,
            title="Dataset Histogram: Stage1 DBSCAN Union Area Ratio",
        )

    print("[Done]")
    print(f"  images={len(rows)}")
    print(
        f"  union_area_ratio: mean={ratio_vals.mean():.6f}, "
        f"p50={np.percentile(ratio_vals, 50):.6f}"
    )
    if args.output_hist_stage1 is not None:
        print(
            f"  stage1_union_area_ratio: mean={stage1_vals.mean():.6f}, "
            f"p50={np.percentile(stage1_vals, 50):.6f}"
        )
    print(f"  json={args.output_json}")
    print(f"  csv={args.output_csv}")
    print(f"  hist={args.output_hist}")


if __name__ == "__main__":
    main()
