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
    valid_area: int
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
    if win >= length:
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
) -> Tuple[np.ndarray, np.ndarray, int]:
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
        return zero, zero, valid_count

    return rg.mean(axis=0), np.median(rg, axis=0), valid_count


def extract_patch_features_sliding(
    img: np.ndarray,
    win_h: int = 8,
    win_w: int = 8,
    stride_h: int = 4,
    stride_w: int = 4,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
) -> List[PatchFeature]:
    h, w = img.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)
    n_rows = int(ys.size)
    n_cols = int(xs.size)

    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    feats: List[PatchFeature] = []
    patch_id = 0
    for gy in range(n_rows):
        for gx in range(n_cols):
            y0 = int(ys[gy])
            x0 = int(xs[gx])
            y1 = min(y0 + win_h, h)
            x1 = min(x0 + win_w, w)

            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            mean_rg, median_rg, valid_area = _patch_rg_mean_median(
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
                    valid_area=int(valid_area),
                    mean_rg=mean_rg,
                    median_rg=median_rg,
                )
            )
            patch_id += 1

    return feats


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


def _largest_connected_component_patch_ids(
    selected_patch_ids: Sequence[int],
    patch_feats: Sequence[PatchFeature],
) -> Tuple[List[int], int]:
    if not selected_patch_ids:
        return [], 0

    patch_by_id = {int(feat.patch_id): feat for feat in patch_feats}
    selected_set = {int(pid) for pid in selected_patch_ids if int(pid) in patch_by_id}
    if not selected_set:
        return [], 0

    coord_to_pid = {
        (int(feat.grid_row), int(feat.grid_col)): int(feat.patch_id)
        for feat in patch_feats
        if int(feat.patch_id) in selected_set
    }
    visited = set()
    best_area = 0
    best_component: List[int] = []

    for pid in selected_patch_ids:
        pid = int(pid)
        if pid not in selected_set or pid in visited:
            continue

        feat = patch_by_id[pid]
        stack = [(int(feat.grid_row), int(feat.grid_col))]
        visited.add(pid)
        component: List[int] = []
        area = 0

        while stack:
            cy, cx = stack.pop()
            cur_pid = coord_to_pid.get((cy, cx))
            if cur_pid is None:
                continue

            component.append(cur_pid)
            area += int(patch_by_id[cur_pid].area)

            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                nbr_pid = coord_to_pid.get((ny, nx))
                if nbr_pid is None or nbr_pid in visited:
                    continue
                visited.add(nbr_pid)
                stack.append((ny, nx))

        if area > best_area:
            best_area = area
            best_component = component

    return sorted(best_component), best_area


def _union_cover_mask(
    patch_feats: Sequence[PatchFeature],
    selected_patch_ids: Sequence[int],
    valid_mask: np.ndarray,
) -> np.ndarray:
    h, w = valid_mask.shape
    cover = np.zeros((h, w), dtype=bool)
    for pid in selected_patch_ids:
        pid = int(pid)
        if pid < 0 or pid >= len(patch_feats):
            continue
        x0, y0, x1, y1 = patch_feats[pid].bbox
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        cover[y0:y1, x0:x1] = True
    return cover & valid_mask


def compute_moduleA_metrics(
    patch_feats: Sequence[PatchFeature],
    dbscan_eps: float,
    dbscan_min_samples: int,
    chain_eps: float,
    refined_min_cluster_size: int,
    component_max_diameter: float,
    total_image_area: int,
    valid_mask: np.ndarray,
) -> Dict:
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)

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

    set_mean = set(idx_mean.tolist())
    set_median = set(idx_median.tolist())
    union_idx = sorted(set_mean & set_median)
    set_mean_raw = set(idx_mean_raw.tolist())
    set_median_raw = set(idx_median_raw.tolist())
    raw_union_idx = sorted(set_mean_raw & set_median_raw)

    union_mask = _union_cover_mask(
        patch_feats=patch_feats,
        selected_patch_ids=union_idx,
        valid_mask=valid_mask,
    )
    union_area = int(union_mask.sum())
    raw_union_mask = _union_cover_mask(
        patch_feats=patch_feats,
        selected_patch_ids=raw_union_idx,
        valid_mask=valid_mask,
    )
    raw_union_area = int(raw_union_mask.sum())

    largest_cc_patch_ids, largest_cc_bbox_area = _largest_connected_component_patch_ids(
        selected_patch_ids=union_idx,
        patch_feats=patch_feats,
    )
    largest_cc_mask = _union_cover_mask(
        patch_feats=patch_feats,
        selected_patch_ids=largest_cc_patch_ids,
        valid_mask=valid_mask,
    )
    largest_cc_area = int(largest_cc_mask.sum())

    union_area_ratio = float(union_area / max(int(total_image_area), 1))
    raw_union_area_ratio = float(raw_union_area / max(int(total_image_area), 1))
    largest_cc_area_ratio = float(largest_cc_area / max(int(total_image_area), 1))

    return {
        "total_patch_count": int(len(patch_feats)),
        "raw_largest_count_mean": int(idx_mean_raw.size),
        "raw_largest_count_median": int(idx_median_raw.size),
        "refined_cluster_count_mean": int(n_mean_refined),
        "refined_cluster_count_median": int(n_median_refined),
        "largest_count_mean": int(idx_mean.size),
        "largest_count_median": int(idx_median.size),
        "raw_union_count": int(len(raw_union_idx)),
        "raw_union_patch_ids": raw_union_idx,
        "raw_union_area": int(raw_union_area),
        "raw_union_area_ratio": raw_union_area_ratio,
        "union_count": int(len(union_idx)),
        "union_patch_ids": union_idx,
        "union_area": int(union_area),
        "union_area_ratio": union_area_ratio,
        "largest_connected_cluster_patch_count": int(len(largest_cc_patch_ids)),
        "largest_connected_cluster_patch_ids": largest_cc_patch_ids,
        "largest_connected_cluster_bbox_area": int(largest_cc_bbox_area),
        "largest_connected_cluster_area": int(largest_cc_area),
        "largest_connected_cluster_area_ratio": largest_cc_area_ratio,
        # Keep these fields for downstream compatibility, but align them to union-area logic.
        "largest_union_cluster_area_ratio": union_area_ratio,
        "largest_union_cluster_area_ratio_recomputed": union_area_ratio,
    }


def process_single_image(
    image_path: Path,
    win_h: int = 8,
    win_w: int = 8,
    stride_h: int = 4,
    stride_w: int = 4,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
    dbscan_eps: float = 0.02,
    dbscan_min_samples: int = 2,
    chain_eps: float = 0.008,
    refined_min_cluster_size: int = 2,
    component_max_diameter: float = 0.0,
) -> Dict:
    img = _read_image_lossless(image_path)
    total_image_area = int(img.shape[0] * img.shape[1])
    valid_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )
    patch_feats = extract_patch_features_sliding(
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

    metrics = compute_moduleA_metrics(
        patch_feats=patch_feats,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
        total_image_area=total_image_area,
        valid_mask=valid_mask,
    )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "min_valid_ratio": float(min_valid_ratio),
        "min_valid_pixels": int(min_valid_pixels),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "chain_eps": float(chain_eps),
        "refined_min_cluster_size": int(refined_min_cluster_size),
        "component_max_diameter": float(component_max_diameter),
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
    title: str = "Union Area Ratio Histogram",
    xlabel: str = "union_area_ratio",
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
    ax.set_xlabel(xlabel)
    ax.set_ylabel("image count")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name)


def _hist_title_for_group(group_name: str) -> str:
    low = group_name.lower()
    domain = "BLF" if "blf" in low else "non-BLF"
    cls = "pure" if "pure" in low else "mix" if "mix" in low else group_name
    return f"{domain} {cls} Sliding Window Histogram: Union Area Ratio"


def _hist_title_for_group_raw(group_name: str) -> str:
    low = group_name.lower()
    domain = "BLF" if "blf" in low else "non-BLF"
    cls = "pure" if "pure" in low else "mix" if "mix" in low else group_name
    return f"{domain} {cls} Sliding Window Histogram: Raw DBSCAN Union Area Ratio"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ModuleA SW: extract sliding windows, apply 5%-95% brightness mask, "
            "run dual DBSCAN on window mean/median rg, use overlap windows as single-color, "
            "and report masked union area ratio against the full image area."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/mix"),
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/pure"),
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/mix_blf"),
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/pure_blf"),
        ],
        help="One or more image paths or directories containing images.",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v4/slide-window/w-16/moduleA_sw_results.json"),
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v4/slide-window/w-16/moduleA_sw_results.csv"),
    )
    parser.add_argument(
        "--output_hist_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v4/slide-window/w-16"),
        help="Histogram output directory for union_area_ratio.",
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
        default=300,
        help="Randomly sample N images from each input dir (only when --max_images<=0).",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260413,
        help="Random seed for --random_sample.",
    )
    parser.add_argument("--win_h", type=int, default=16)
    parser.add_argument("--win_w", type=int, default=16)
    parser.add_argument("--stride_h", type=int, default=8)
    parser.add_argument("--stride_w", type=int, default=8)
    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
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
        default=0.0,
        help=(
            "Optional max diameter for refined sub-clusters (<=0 disables). "
            "If exceeded, the component is split by complete-linkage at this threshold."
        ),
    )
    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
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

    rows: List[Dict] = []
    grouped_rows: Dict[str, List[Dict]] = {}
    total_images = 0

    for input_path in args.input:
        paths = _collect_images(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
        )
        if not paths:
            raise RuntimeError(f"No images found under {input_path}")

        group_name = input_path.stem if input_path.is_dir() else input_path.parent.stem
        group_rows: List[Dict] = []
        grouped_rows[group_name] = group_rows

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
            )
            row["source_name"] = group_name
            row["source_path"] = str(input_path)
            rows.append(row)
            group_rows.append(row)
            total_images += 1

            if i % 100 == 0 or i == len(paths):
                print(f"processed {i}/{len(paths)} from {group_name}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_hist_dir.mkdir(parents=True, exist_ok=True)

    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "source_name",
        "source_path",
        "image_name",
        "image_path",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "min_valid_ratio",
        "min_valid_pixels",
        "dbscan_eps",
        "dbscan_min_samples",
        "chain_eps",
        "refined_min_cluster_size",
        "component_max_diameter",
        "total_patch_count",
        "raw_largest_count_mean",
        "raw_largest_count_median",
        "refined_cluster_count_mean",
        "refined_cluster_count_median",
        "largest_count_mean",
        "largest_count_median",
        "raw_union_count",
        "raw_union_area",
        "raw_union_area_ratio",
        "union_count",
        "union_area",
        "union_area_ratio",
        "largest_connected_cluster_patch_count",
        "largest_connected_cluster_area",
        "largest_connected_cluster_area_ratio",
        "largest_union_cluster_area_ratio",
        "largest_union_cluster_area_ratio_recomputed",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_keys})

    for group_name, group_rows in grouped_rows.items():
        ratio_vals = np.asarray([r["union_area_ratio"] for r in group_rows], dtype=np.float64)
        hist_path = args.output_hist_dir / f"{_sanitize_name(group_name)}_sw_union_area_ratio_hist.png"
        _plot_ratio_histogram(
            ratios=ratio_vals,
            out_path=hist_path,
            bins=args.hist_bins,
            title=_hist_title_for_group(group_name),
            xlabel="union_area_ratio",
        )
        raw_ratio_vals = np.asarray([r["raw_union_area_ratio"] for r in group_rows], dtype=np.float64)
        raw_hist_path = args.output_hist_dir / f"{_sanitize_name(group_name)}_sw_raw_union_area_ratio_hist.png"
        _plot_ratio_histogram(
            ratios=raw_ratio_vals,
            out_path=raw_hist_path,
            bins=args.hist_bins,
            title=_hist_title_for_group_raw(group_name),
            xlabel="raw_union_area_ratio",
        )

    all_ratio_vals = np.asarray([r["union_area_ratio"] for r in rows], dtype=np.float64)
    all_hist_path = args.output_hist_dir / "all_sw_union_area_ratio_hist.png"
    _plot_ratio_histogram(
        ratios=all_ratio_vals,
        out_path=all_hist_path,
        bins=args.hist_bins,
        title="All Inputs Histogram: Union Area Ratio",
        xlabel="union_area_ratio",
    )
    all_raw_ratio_vals = np.asarray([r["raw_union_area_ratio"] for r in rows], dtype=np.float64)
    all_raw_hist_path = args.output_hist_dir / "all_sw_raw_union_area_ratio_hist.png"
    _plot_ratio_histogram(
        ratios=all_raw_ratio_vals,
        out_path=all_raw_hist_path,
        bins=args.hist_bins,
        title="All Inputs Histogram: Raw DBSCAN Union Area Ratio",
        xlabel="raw_union_area_ratio",
    )

    print("[Done]")
    print(f"  images={total_images}")
    print(
        f"  union_area_ratio: mean={all_ratio_vals.mean():.6f}, "
        f"p50={np.percentile(all_ratio_vals, 50):.6f}"
    )
    print(
        f"  raw_union_area_ratio: mean={all_raw_ratio_vals.mean():.6f}, "
        f"p50={np.percentile(all_raw_ratio_vals, 50):.6f}"
    )
    print(f"  json={args.output_json}")
    print(f"  csv={args.output_csv}")
    print(f"  hist_dir={args.output_hist_dir}")


if __name__ == "__main__":
    main()
