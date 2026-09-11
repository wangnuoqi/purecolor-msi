#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#python /mnt/d/nuoqi/Pure-Color/RGB-Feature/feat_extract_v5.py --input /mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/mix --random_sample 300

from __future__ import annotations

import argparse
import csv
import heapq
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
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


def _patch_edges(length: int, n_split: int) -> np.ndarray:
    return np.linspace(0, length, n_split + 1, dtype=int)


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


def extract_patch_features(
    img: np.ndarray,
    grid_size: int = 20,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
) -> List[PatchFeature]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)

    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    feats: List[PatchFeature] = []
    patch_id = 0
    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])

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
            patch_id += 1

    return feats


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
    versions = np.zeros(n, dtype=np.int64)
    members: List[List[int]] = [[i] for i in range(n)]

    heap: List[Tuple[float, int, int, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            heapq.heappush(heap, (float(dmat[i, j]), i, j, 0, 0))

    while heap:
        dist, i, j, vi, vj = heapq.heappop(heap)
        if dist > dist_threshold:
            break
        if not active[i] or not active[j]:
            continue
        if versions[i] != vi or versions[j] != vj:
            continue

        # Merge cluster j into cluster i.
        members[i].extend(members[j])
        members[j] = []
        active[j] = False
        versions[i] += 1

        for k in np.where(active)[0].tolist():
            if k == i:
                continue
            new_dist = max(float(dmat[i, k]), float(dmat[j, k]))
            dmat[i, k] = new_dist
            dmat[k, i] = new_dist
            heapq.heappush(heap, (new_dist, i, k, int(versions[i]), int(versions[k])))

    labels = np.full(n, -1, dtype=int)
    cluster_id = 0
    for i in np.where(active)[0].tolist():
        if len(members[i]) < min_cluster_size:
            continue
        labels[np.asarray(members[i], dtype=int)] = cluster_id
        cluster_id += 1

    return labels


def _largest_cluster_indices(labels: np.ndarray) -> np.ndarray:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0,), dtype=int)
    largest_label = Counter(valid.tolist()).most_common(1)[0][0]
    return np.where(labels == largest_label)[0]


def _largest_connected_area_on_grid(
    selected_patch_ids: Sequence[int],
    patch_areas: np.ndarray,
    grid_size: int,
) -> int:
    if not selected_patch_ids:
        return 0

    mask = np.zeros((grid_size, grid_size), dtype=bool)
    for pid in selected_patch_ids:
        gy = pid // grid_size
        gx = pid % grid_size
        mask[gy, gx] = True

    visited = np.zeros_like(mask, dtype=bool)
    best_area = 0

    for y in range(grid_size):
        for x in range(grid_size):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            area = 0
            while stack:
                cy, cx = stack.pop()
                pid = cy * grid_size + cx
                area += int(patch_areas[pid])

                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < grid_size and 0 <= nx < grid_size and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            best_area = max(best_area, area)

    return best_area


def compute_moduleA_metrics(
    patch_feats: Sequence[PatchFeature],
    grid_size: int,
    complete_dist_threshold: float,
    complete_min_cluster_size: int,
) -> Dict:
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)
    patch_areas = np.asarray([x.area for x in patch_feats], dtype=np.int64)

    labels_mean = _complete_linkage_labels(
        mean_points,
        dist_threshold=complete_dist_threshold,
        min_cluster_size=complete_min_cluster_size,
    )
    labels_median = _complete_linkage_labels(
        median_points,
        dist_threshold=complete_dist_threshold,
        min_cluster_size=complete_min_cluster_size,
    )

    idx_mean = _largest_cluster_indices(labels_mean)
    idx_median = _largest_cluster_indices(labels_median)

    set_mean = set(idx_mean.tolist())
    set_median = set(idx_median.tolist())
    union_idx = sorted(set_mean & set_median)

    total_area = int(patch_areas.sum())
    union_area = int(patch_areas[np.asarray(union_idx, dtype=int)].sum()) if union_idx else 0
    largest_union_cc_area = _largest_connected_area_on_grid(
        selected_patch_ids=union_idx,
        patch_areas=patch_areas,
        grid_size=grid_size,
    )

    return {
        "total_patch_count": int(len(patch_feats)),
        "largest_count_mean": int(idx_mean.size),
        "largest_count_median": int(idx_median.size),
        "union_count": int(len(union_idx)),
        "union_patch_ids": union_idx,
        "union_area_ratio": float(union_area / max(total_area, 1)),
        "largest_union_cluster_area_ratio": float(largest_union_cc_area / max(total_area, 1)),
    }


def process_single_image(
    image_path: Path,
    grid_size: int = 20,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
    complete_dist_threshold: float = 0.004,
    complete_min_cluster_size: int = 2,
) -> Dict:
    img = _read_image_lossless(image_path)
    patch_feats = extract_patch_features(
        img=img,
        grid_size=grid_size,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )

    metrics = compute_moduleA_metrics(
        patch_feats=patch_feats,
        grid_size=grid_size,
        complete_dist_threshold=complete_dist_threshold,
        complete_min_cluster_size=complete_min_cluster_size,
    )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "grid_size": int(grid_size),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "complete_dist_threshold": float(complete_dist_threshold),
        "complete_min_cluster_size": int(complete_min_cluster_size),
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


def _parse_float_list(text: str) -> List[float]:
    vals: List[float] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(float(p))
    return vals


def _parse_int_list(text: str) -> List[int]:
    vals: List[int] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(int(p))
    return vals


def _process_one_image_ratio(task: Tuple[str, int, float, float, float, int, float, int]) -> float:
    image_path, grid_size, b_low, b_high, min_valid_ratio, min_valid_pixels, dist_th, min_cluster_size = task
    row = process_single_image(
        image_path=Path(image_path),
        grid_size=grid_size,
        brightness_low_percentile=b_low,
        brightness_high_percentile=b_high,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
        complete_dist_threshold=dist_th,
        complete_min_cluster_size=min_cluster_size,
    )
    return float(row["largest_union_cluster_area_ratio"])


def _compute_ratios_parallel(
    paths: Sequence[Path],
    grid_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    complete_dist_threshold: float,
    complete_min_cluster_size: int,
    num_workers: int,
) -> np.ndarray:
    tasks = [
        (
            str(p),
            int(grid_size),
            float(brightness_low_percentile),
            float(brightness_high_percentile),
            float(min_valid_ratio),
            int(min_valid_pixels),
            float(complete_dist_threshold),
            int(complete_min_cluster_size),
        )
        for p in paths
    ]

    ratios = np.zeros(len(tasks), dtype=np.float64)
    if num_workers <= 1:
        for i, t in enumerate(tasks):
            ratios[i] = _process_one_image_ratio(t)
        return ratios

    max_workers = min(int(num_workers), max(1, os.cpu_count() or 1))
    def _run_pool(executor_cls):
        done = 0
        with executor_cls(max_workers=max_workers) as ex:
            fut_to_idx = {ex.submit(_process_one_image_ratio, t): i for i, t in enumerate(tasks)}
            nonlocal ratios
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                ratios[idx] = fut.result()
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(f"processed {done}/{len(tasks)}")

    try:
        _run_pool(ProcessPoolExecutor)
    except (PermissionError, OSError) as e:
        print(f"[Warn] ProcessPool unavailable ({e}); fallback to ThreadPoolExecutor.")
        _run_pool(ThreadPoolExecutor)
    return ratios


def _save_sweep_summary_csv(rows: List[Dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "run_id",
        "image_count",
        "grid_size",
        "complete_dist_threshold",
        "complete_min_cluster_size",
        "ratio_mean",
        "ratio_p50",
        "ratio_p95",
        "elapsed_sec",
        "hist_path",
        "summary_json",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ModuleV5: split image into patches, apply 5%-95% brightness mask, "
            "cluster patch mean/median rg by complete-linkage with distance threshold, "
            "then use union patches as single-color and report largest connected union cluster area ratio."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Single image path or directory containing images.",
    )
    parser.add_argument(
        "--output_hist",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v5_largest_union_cluster_area_ratio_hist.png"
        ),
        help="Histogram output path for largest_union_cluster_area_ratio.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis"),
        help="Root output directory for sweep results.",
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
        help="Randomly sample N images from input dir (only when --max_images<=0).",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260326,
        help="Random seed for --random_sample.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of worker processes for image parallelism (<=0 means CPU count).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Enable automatic parameter sweep.",
    )
    parser.add_argument(
        "--sweep_complete_dist_thresholds",
        type=str,
        default="0.003,0.0035,0.004,0.0045",
        help="Comma-separated list for complete distance threshold sweep.",
    )
    parser.add_argument(
        "--sweep_complete_min_cluster_sizes",
        type=str,
        default="2,3,4,6",
        help="Comma-separated list for complete min cluster size sweep.",
    )
    parser.add_argument(
        "--sweep_dir_name",
        type=str,
        default="v5_sweep",
        help="Sub-directory name under --output_root for sweep outputs.",
    )
#######################################################################################
    parser.add_argument("--grid_size", type=int, default=20)
    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)

    # Complete-linkage hyper-parameters.
    parser.add_argument("--complete_dist_threshold", type=float, default=0.1)
    parser.add_argument("--complete_min_cluster_size", type=int, default=2)
#######################################################################################
    args = parser.parse_args()

    if args.grid_size <= 0:
        raise ValueError("--grid_size must be > 0")
    if args.complete_dist_threshold <= 0:
        raise ValueError("--complete_dist_threshold must be > 0")
    if args.complete_min_cluster_size <= 0:
        raise ValueError("--complete_min_cluster_size must be > 0")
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
    if args.num_workers == 0:
        args.num_workers = max(1, os.cpu_count() or 1)
    if args.num_workers < 0:
        raise ValueError("--num_workers must be >= 0")

    paths = _collect_images(
        path=args.input,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    if not paths:
        raise RuntimeError(f"No images found under {args.input}")
    if not args.sweep:
        t0 = time.time()
        ratio_vals = _compute_ratios_parallel(
            paths=paths,
            grid_size=args.grid_size,
            brightness_low_percentile=args.brightness_low_percentile,
            brightness_high_percentile=args.brightness_high_percentile,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
            complete_dist_threshold=args.complete_dist_threshold,
            complete_min_cluster_size=args.complete_min_cluster_size,
            num_workers=args.num_workers,
        )

        args.output_hist.parent.mkdir(parents=True, exist_ok=True)
        _plot_ratio_histogram(
            ratios=ratio_vals,
            out_path=args.output_hist,
            bins=args.hist_bins,
            title="Dataset Histogram: Largest Union Cluster Area Ratio",
        )

        elapsed = time.time() - t0
        print("[Done]")
        print(f"  images={len(paths)}")
        print(f"  workers={args.num_workers}")
        print(f"  largest_union_cluster_area_ratio: mean={ratio_vals.mean():.6f}, p50={np.percentile(ratio_vals, 50):.6f}")
        print(f"  hist={args.output_hist}")
        print(f"  elapsed_sec={elapsed:.2f}")
        return

    dist_list = _parse_float_list(args.sweep_complete_dist_thresholds)
    size_list = _parse_int_list(args.sweep_complete_min_cluster_sizes)
    if not dist_list:
        raise ValueError("--sweep_complete_dist_thresholds cannot be empty")
    if not size_list:
        raise ValueError("--sweep_complete_min_cluster_sizes cannot be empty")
    if any(x <= 0 for x in dist_list):
        raise ValueError("all sweep dist thresholds must be > 0")
    if any(x <= 0 for x in size_list):
        raise ValueError("all sweep min cluster sizes must be > 0")

    sweep_root = args.output_root / args.sweep_dir_name
    sweep_root.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict] = []
    run_id = 0
    total_runs = len(dist_list) * len(size_list)
    for dist_th in dist_list:
        for min_sz in size_list:
            run_id += 1
            print(f"[Sweep {run_id}/{total_runs}] dist={dist_th:.6f}, min_cluster_size={min_sz}")
            t0 = time.time()
            ratio_vals = _compute_ratios_parallel(
                paths=paths,
                grid_size=args.grid_size,
                brightness_low_percentile=args.brightness_low_percentile,
                brightness_high_percentile=args.brightness_high_percentile,
                min_valid_ratio=args.min_valid_ratio,
                min_valid_pixels=args.min_valid_pixels,
                complete_dist_threshold=dist_th,
                complete_min_cluster_size=min_sz,
                num_workers=args.num_workers,
            )
            elapsed = time.time() - t0

            run_name = f"dist_{dist_th:.6f}_min_{min_sz}"
            run_dir = sweep_root / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            hist_path = run_dir / "largest_union_cluster_area_ratio_hist.png"
            _plot_ratio_histogram(
                ratios=ratio_vals,
                out_path=hist_path,
                bins=args.hist_bins,
                title=f"V5 Sweep: dist={dist_th:.6f}, min_cluster_size={min_sz}",
            )

            summary = {
                "image_count": int(len(paths)),
                "grid_size": int(args.grid_size),
                "brightness_low_percentile": float(args.brightness_low_percentile),
                "brightness_high_percentile": float(args.brightness_high_percentile),
                "min_valid_ratio": float(args.min_valid_ratio),
                "min_valid_pixels": int(args.min_valid_pixels),
                "complete_dist_threshold": float(dist_th),
                "complete_min_cluster_size": int(min_sz),
                "num_workers": int(args.num_workers),
                "ratio_mean": float(np.mean(ratio_vals)),
                "ratio_p50": float(np.percentile(ratio_vals, 50)),
                "ratio_p95": float(np.percentile(ratio_vals, 95)),
                "elapsed_sec": float(elapsed),
                "hist_path": str(hist_path),
            }
            summary_json = run_dir / "summary.json"
            with summary_json.open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

            summary_rows.append(
                {
                    "run_id": run_id,
                    **summary,
                    "summary_json": str(summary_json),
                }
            )

    summary_csv = sweep_root / "sweep_summary.csv"
    _save_sweep_summary_csv(summary_rows, summary_csv)

    print("[Sweep Done]")
    print(f"  runs={total_runs}")
    print(f"  images_per_run={len(paths)}")
    print(f"  workers={args.num_workers}")
    print(f"  output_root={sweep_root}")
    print(f"  summary_csv={summary_csv}")


if __name__ == "__main__":
    main()
