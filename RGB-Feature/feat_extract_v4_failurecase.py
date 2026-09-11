#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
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
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> Dict:
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)
    patch_areas = np.asarray([x.area for x in patch_feats], dtype=np.int64)

    labels_mean = _dbscan_labels(mean_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    labels_median = _dbscan_labels(median_points, eps=dbscan_eps, min_samples=dbscan_min_samples)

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
    dbscan_eps: float = 0.02,
    dbscan_min_samples: int = 2,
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
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
    )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "grid_size": int(grid_size),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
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


def _copy_failure_cases_and_hist(
    rows: List[Dict],
    failure_threshold: float,
    failure_output_dir: Path,
) -> Tuple[int, Path]:
    failure_output_dir.mkdir(parents=True, exist_ok=True)

    failure_rows = [r for r in rows if float(r["largest_union_cluster_area_ratio"]) > failure_threshold]
    for r in failure_rows:
        src = Path(str(r["image_path"]))
        if not src.exists():
            continue
        dst = failure_output_dir / src.name
        if dst.exists():
            # Avoid overwriting when duplicate names appear from different subfolders.
            dst = failure_output_dir / f"{src.stem}_{abs(hash(str(src))) % 100000:05d}{src.suffix}"
        shutil.copy2(src, dst)

    failure_hist_path = failure_output_dir / "mixtest_failurecase_largest_union_cluster_area_ratio_hist.png"
    failure_ratios = np.asarray(
        [float(r["largest_union_cluster_area_ratio"]) for r in failure_rows],
        dtype=np.float64,
    )
    if failure_ratios.size > 0:
        _plot_ratio_histogram(
            ratios=failure_ratios,
            out_path=failure_hist_path,
            bins=40,
            title=f"Failure Cases Histogram (> {failure_threshold:.2f})",
        )
    else:
        failure_hist_path.write_text("No failure cases found.\n", encoding="utf-8")

    return len(failure_rows), failure_hist_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ModuleA: split image into 20x20 patches, apply 5%-95% brightness mask, "
            "cluster patch mean/median rg (DBSCAN), then use union patches as single-color and "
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
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/moduleA_results.json"),
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/moduleA_results.csv"),
    )
    parser.add_argument(
        "--output_hist",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/moduleA_largest_union_cluster_area_ratio_hist.png"
        ),
        help="Histogram output path for largest_union_cluster_area_ratio.",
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
        help="Randomly sample N images from input dir (only when --max_images<=0). Default=300.",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260326,
        help="Random seed for --random_sample.",
    )
    parser.add_argument(
        "--failure_threshold",
        type=float,
        default=0.80,
        help="largest_union_cluster_area_ratio > threshold will be exported as failure cases.",
    )
    parser.add_argument(
        "--failure_output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v4/test_result/mixtest-failurecase-all"),
        help="Directory to store failure-case images and failure-case histogram.",
    )
#######################################################################################
    # Your requested patch split is 20x20; keep it default and configurable.
    parser.add_argument("--grid_size", type=int, default=30)
    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)

    # DBSCAN hyper-parameters (you asked to leave this tunable).
    parser.add_argument("--dbscan_eps", type=float, default=0.005)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
#######################################################################################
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
    if args.hist_bins <= 0:
        raise ValueError("--hist_bins must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if not (0.0 <= args.failure_threshold <= 1.0):
        raise ValueError("--failure_threshold must be in [0, 1]")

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
            grid_size=args.grid_size,
            brightness_low_percentile=args.brightness_low_percentile,
            brightness_high_percentile=args.brightness_high_percentile,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
        )
        rows.append(row)

        if i % 100 == 0 or i == len(paths):
            print(f"processed {i}/{len(paths)}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_hist.parent.mkdir(parents=True, exist_ok=True)

    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "image_name",
        "image_path",
        "grid_size",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "dbscan_eps",
        "dbscan_min_samples",
        "total_patch_count",
        "largest_count_mean",
        "largest_count_median",
        "union_count",
        "union_area_ratio",
        "largest_union_cluster_area_ratio",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_keys})

    ratio_vals = np.asarray([r["largest_union_cluster_area_ratio"] for r in rows], dtype=np.float64)
    _plot_ratio_histogram(
        ratios=ratio_vals,
        out_path=args.output_hist,
        bins=args.hist_bins,
        title="Dataset Histogram: Largest Union Cluster Area Ratio",
    )
    failure_count, failure_hist_path = _copy_failure_cases_and_hist(
        rows=rows,
        failure_threshold=args.failure_threshold,
        failure_output_dir=args.failure_output_dir,
    )

    print("[Done]")
    print(f"  images={len(rows)}")
    print(f"  largest_union_cluster_area_ratio: mean={ratio_vals.mean():.6f}, p50={np.percentile(ratio_vals, 50):.6f}")
    print(f"  json={args.output_json}")
    print(f"  csv={args.output_csv}")
    print(f"  hist={args.output_hist}")
    print(f"  failure_threshold={args.failure_threshold:.3f}")
    print(f"  failure_count={failure_count}")
    print(f"  failure_dir={args.failure_output_dir}")
    print(f"  failure_hist={failure_hist_path}")


if __name__ == "__main__":
    main()
