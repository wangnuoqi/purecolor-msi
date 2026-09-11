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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class ImagePatchRecord:
    dataset: str
    group: str  # "pos" or "neg"
    image_name: str
    image_path: str
    mean_points: np.ndarray   # [N, 2]
    median_points: np.ndarray # [N, 2]
    patch_areas: np.ndarray   # [N]
    total_area: int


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


def extract_image_patch_features(
    img: np.ndarray,
    grid_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, grid_size)
    xs = _patch_edges(w, grid_size)

    mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    mean_points: List[np.ndarray] = []
    median_points: List[np.ndarray] = []
    patch_areas: List[int] = []

    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            patch = img[y0:y1, x0:x1, :3]
            patch_mask = mask[y0:y1, x0:x1]

            mean_rg, median_rg = _patch_rg_mean_median(
                patch=patch,
                patch_mask=patch_mask,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
            mean_points.append(mean_rg)
            median_points.append(median_rg)
            patch_areas.append(int((y1 - y0) * (x1 - x0)))

    return (
        np.asarray(mean_points, dtype=np.float64),
        np.asarray(median_points, dtype=np.float64),
        np.asarray(patch_areas, dtype=np.int64),
        int(h * w),
    )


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


def _intersection_ratio_for_record(
    rec: ImagePatchRecord,
    eps: float,
    min_samples: int,
) -> Dict:
    labels_mean = _dbscan_labels(rec.mean_points, eps=eps, min_samples=min_samples)
    labels_median = _dbscan_labels(rec.median_points, eps=eps, min_samples=min_samples)

    idx_mean = _largest_cluster_indices(labels_mean)
    idx_median = _largest_cluster_indices(labels_median)

    set_mean = set(idx_mean.tolist())
    set_median = set(idx_median.tolist())
    inter = sorted(set_mean & set_median)

    n_total_patches = int(rec.mean_points.shape[0])
    inter_area = int(rec.patch_areas[np.asarray(inter, dtype=int)].sum()) if inter else 0
    patch_ratio = float(len(inter) / max(n_total_patches, 1))
    area_ratio = float(inter_area / max(rec.total_area, 1))

    return {
        "dataset": rec.dataset,
        "group": rec.group,
        "image_name": rec.image_name,
        "image_path": rec.image_path,
        "total_patch_count": int(n_total_patches),
        "largest_count_mean": int(idx_mean.size),
        "largest_count_median": int(idx_median.size),
        "intersection_count": int(len(inter)),
        "intersection_patch_ratio": patch_ratio,
        "intersection_area_ratio": area_ratio,
    }


def _collect_image_paths(
    data_dir: Path,
    max_images: int = 0,
    random_sample: int = 0,
    rng: Optional[random.Random] = None,
) -> List[Path]:
    paths = sorted([p for p in data_dir.rglob("*") if p.suffix.lower() in IMG_SUFFIXES])
    if max_images > 0:
        return paths[:max_images]
    if random_sample > 0:
        n_pick = min(random_sample, len(paths))
        picker = rng if rng is not None else random.Random(20260326)
        sampled = picker.sample(paths, k=n_pick)
        return sorted(sampled, key=lambda p: p.name)
    return paths


def _parse_eps_candidates(raw: str) -> List[float]:
    txt = raw.strip()
    if not txt:
        raise ValueError("--eps_candidates is empty")

    if ":" in txt:
        parts = txt.split(":")
        if len(parts) != 3:
            raise ValueError(
                "--eps_candidates with ':' must be start:end:num, e.g. 0.01:0.005:40"
            )
        start, end, num = float(parts[0]), float(parts[1]), int(parts[2])
        if num <= 1:
            raise ValueError("eps candidate num must be > 1")
        # Supports descending ranges, e.g. 0.01:0.005:40
        vals = np.linspace(start, end, num=num, dtype=np.float64)
        return [float(v) for v in vals]

    vals = [float(x.strip()) for x in txt.split(",") if x.strip()]
    if not vals:
        raise ValueError("--eps_candidates list is empty")
    return vals


def _dataset_stats_from_rows(rows: Sequence[Dict], threshold: float) -> Dict[str, float]:
    ratios = np.asarray([r["intersection_patch_ratio"] for r in rows], dtype=np.float64)
    if ratios.size == 0:
        return {
            "count": 0,
            "pass_rate": 0.0,
            "min_ratio": 0.0,
            "mean_ratio": 0.0,
            "p05_ratio": 0.0,
            "p95_ratio": 0.0,
        }
    return {
        "count": int(ratios.size),
        "pass_rate": float(np.mean(ratios >= threshold)),
        "min_ratio": float(np.min(ratios)),
        "mean_ratio": float(np.mean(ratios)),
        "p05_ratio": float(np.percentile(ratios, 5)),
        "p95_ratio": float(np.percentile(ratios, 95)),
    }


def _plot_hist(
    rows: Sequence[Dict],
    out_path: Path,
    title: str,
    guide_lines: Sequence[Tuple[float, str, str]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vals = np.asarray([r["intersection_patch_ratio"] for r in rows], dtype=np.float64)
    fig = plt.figure(figsize=(8, 4.5), dpi=180)
    ax = fig.add_subplot(1, 1, 1)

    bins = np.linspace(0.0, 1.0, 41)
    ax.hist(vals, bins=bins, color="#264653", alpha=0.88, edgecolor="white")
    if vals.size > 0:
        p95 = float(np.percentile(vals, 95))
        ax.axvline(p95, color="#457b9d", linewidth=1.4, linestyle="-.", label=f"p95={p95:.3f}")
    for v, color, label in guide_lines:
        ax.axvline(v, color=color, linewidth=1.4, linestyle="--", label=label)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("intersection patch ratio")
    ax.set_ylabel("image count")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.55)
    if guide_lines:
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _load_records_for_dirs(
    dirs: Sequence[Path],
    group: str,
    grid_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    max_images_per_dir: int,
    random_sample_per_dir: int,
    random_seed: int,
) -> Tuple[List[ImagePatchRecord], List[str]]:
    out: List[ImagePatchRecord] = []
    names: List[str] = []
    base_rng = random.Random(random_seed)
    for d in dirs:
        if not d.exists():
            raise FileNotFoundError(f"Dataset directory not found: {d}")

        dataset_name = f"{group}:{d.name}"
        names.append(dataset_name)
        # Use a per-directory deterministic seed to keep sampling reproducible.
        dir_rng = random.Random(base_rng.randint(0, 10**9))
        paths = _collect_image_paths(
            d,
            max_images=max_images_per_dir,
            random_sample=random_sample_per_dir,
            rng=dir_rng,
        )
        if not paths:
            raise RuntimeError(f"No images found in {d}")

        print(f"[Load] group={group} dataset={dataset_name} images={len(paths)}")
        for i, p in enumerate(paths, start=1):
            img = _read_image_lossless(p)
            mean_pts, median_pts, patch_areas, total_area = extract_image_patch_features(
                img=img,
                grid_size=grid_size,
                brightness_low_percentile=brightness_low_percentile,
                brightness_high_percentile=brightness_high_percentile,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
            out.append(
                ImagePatchRecord(
                    dataset=dataset_name,
                    group=group,
                    image_name=p.name,
                    image_path=str(p),
                    mean_points=mean_pts,
                    median_points=median_pts,
                    patch_areas=patch_areas,
                    total_area=total_area,
                )
            )
            if i % 100 == 0 or i == len(paths):
                print(f"  loaded {i}/{len(paths)}")

    return out, names


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Search DBSCAN eps on pos/neg datasets using 20x20 patch rg mean/median dual-cluster intersection area ratio."
        )
    )
    parser.add_argument(
        "--pos_dirs",
        type=Path,
        nargs="+",
        default=[
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/purecolorv1"),
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/purecolorv2/demosaiced"),
        ],
        help="Positive (pure-color) dataset directories.",
    )
    parser.add_argument(
        "--neg_dirs",
        type=Path,
        nargs="+",
        default=[Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/val/mix")],
        help="Negative (non-pure) dataset directories.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/feature-v4/param-search"),
        help="Output directory.",
    )
    parser.add_argument("--grid_size", type=int, default=30, help="Patch grid size, default 20.")
    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument(
        "--eps_candidates",
        type=str,
        default="0.01:0.005:40",
        help="Either start:end:num or comma list, e.g. 0.01:0.005:40 or 0.01,0.009,0.008",
    )
    parser.add_argument(
        "--pos_min_ratio_threshold",
        type=float,
        default=0.80,
        help="Positive set constraint: min_ratio must be >= this value.",
    )
    parser.add_argument(
        "--pos_pass_rate_threshold",
        type=float,
        default=0.95,
        help="Positive set constraint: pass_rate (ratio>=0.8) must be >= this value.",
    )
    parser.add_argument(
        "--neg_pass_rate_max",
        type=float,
        default=0.20,
        help="Negative set constraint: pass_rate (ratio>=0.8) must be <= this value.",
    )
    parser.add_argument(
        "--pass_ratio_threshold",
        type=float,
        default=0.80,
        help="Threshold used to compute pass_rate (ratio >= pass_ratio_threshold).",
    )
    parser.add_argument(
        "--max_images_per_dir",
        type=int,
        default=0,
        help="For quick debug. <=0 means use all images.",
    )
    parser.add_argument(
        "--sample_pos_per_dir",
        type=int,
        default=300,
        help="Randomly sample this many images per positive directory (<=0 means use all).",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260326,
        help="Random seed for positive sampling.",
    )
    args = parser.parse_args()

    if args.grid_size <= 0:
        raise ValueError("--grid_size must be > 0")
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
    if args.sample_pos_per_dir < 0:
        raise ValueError("--sample_pos_per_dir must be >= 0")
    if not (0.0 <= args.pos_min_ratio_threshold <= 1.0):
        raise ValueError("--pos_min_ratio_threshold must be in [0, 1]")
    if not (0.0 <= args.pos_pass_rate_threshold <= 1.0):
        raise ValueError("--pos_pass_rate_threshold must be in [0, 1]")
    if not (0.0 <= args.neg_pass_rate_max <= 1.0):
        raise ValueError("--neg_pass_rate_max must be in [0, 1]")
    if not (0.0 <= args.pass_ratio_threshold <= 1.0):
        raise ValueError("--pass_ratio_threshold must be in [0, 1]")

    eps_candidates = _parse_eps_candidates(args.eps_candidates)
    if any(e <= 0 for e in eps_candidates):
        raise ValueError("all eps candidates must be > 0")

    pos_records, pos_names = _load_records_for_dirs(
        dirs=args.pos_dirs,
        group="pos",
        grid_size=args.grid_size,
        brightness_low_percentile=args.brightness_low_percentile,
        brightness_high_percentile=args.brightness_high_percentile,
        min_valid_ratio=args.min_valid_ratio,
        min_valid_pixels=args.min_valid_pixels,
        max_images_per_dir=args.max_images_per_dir,
        random_sample_per_dir=args.sample_pos_per_dir,
        random_seed=args.sample_seed,
    )
    neg_records, neg_names = _load_records_for_dirs(
        dirs=args.neg_dirs,
        group="neg",
        grid_size=args.grid_size,
        brightness_low_percentile=args.brightness_low_percentile,
        brightness_high_percentile=args.brightness_high_percentile,
        min_valid_ratio=args.min_valid_ratio,
        min_valid_pixels=args.min_valid_pixels,
        max_images_per_dir=args.max_images_per_dir,
        random_sample_per_dir=0,
        random_seed=args.sample_seed,
    )

    if not pos_records:
        raise RuntimeError("No positive samples loaded.")
    if not neg_records:
        raise RuntimeError("No negative samples loaded.")

    all_records = pos_records + neg_records
    dataset_names = pos_names + neg_names

    print(f"[Search] total images={len(all_records)}, eps_candidates={len(eps_candidates)}")
    search_rows: List[Dict] = []
    feasible_eps: List[float] = []

    # Fallback ranking if no eps satisfies all hard constraints.
    fallback_best_key = None
    fallback_best_eps = None

    for eps in eps_candidates:
        per_img_rows = [
            _intersection_ratio_for_record(rec, eps=eps, min_samples=args.dbscan_min_samples)
            for rec in all_records
        ]

        pos_rows = [x for x in per_img_rows if x["group"] == "pos"]
        neg_rows = [x for x in per_img_rows if x["group"] == "neg"]

        pos_stats = _dataset_stats_from_rows(pos_rows, args.pass_ratio_threshold)
        neg_stats = _dataset_stats_from_rows(neg_rows, args.pass_ratio_threshold)
        overall_stats = _dataset_stats_from_rows(per_img_rows, args.pass_ratio_threshold)

        pos_ok_min = pos_stats["min_ratio"] >= args.pos_min_ratio_threshold
        pos_ok_pass = pos_stats["pass_rate"] >= args.pos_pass_rate_threshold
        neg_ok_pass = neg_stats["pass_rate"] <= args.neg_pass_rate_max
        feasible = bool(pos_ok_min and pos_ok_pass and neg_ok_pass)

        row = {
            "eps": float(eps),
            "feasible": int(feasible),
            "pos_pass_rate": float(pos_stats["pass_rate"]),
            "pos_min_ratio": float(pos_stats["min_ratio"]),
            "pos_mean_ratio": float(pos_stats["mean_ratio"]),
            "neg_pass_rate": float(neg_stats["pass_rate"]),
            "neg_min_ratio": float(neg_stats["min_ratio"]),
            "neg_mean_ratio": float(neg_stats["mean_ratio"]),
            "all_mean_ratio": float(overall_stats["mean_ratio"]),
            "all_p05_ratio": float(overall_stats["p05_ratio"]),
            "all_p95_ratio": float(overall_stats["p95_ratio"]),
        }

        for ds in dataset_names:
            ds_rows = [x for x in per_img_rows if x["dataset"] == ds]
            ds_stats = _dataset_stats_from_rows(ds_rows, args.pass_ratio_threshold)
            row[f"{ds}_pass_rate"] = float(ds_stats["pass_rate"])
            row[f"{ds}_min_ratio"] = float(ds_stats["min_ratio"])
            row[f"{ds}_mean_ratio"] = float(ds_stats["mean_ratio"])

        search_rows.append(row)

        if feasible:
            feasible_eps.append(float(eps))

        # fallback: maximize number of satisfied constraints, then smaller violation, then smaller eps
        n_ok = int(pos_ok_min) + int(pos_ok_pass) + int(neg_ok_pass)
        pos_min_gap = pos_stats["min_ratio"] - args.pos_min_ratio_threshold
        pos_pass_gap = pos_stats["pass_rate"] - args.pos_pass_rate_threshold
        neg_pass_gap = args.neg_pass_rate_max - neg_stats["pass_rate"]
        worst_gap = min(pos_min_gap, pos_pass_gap, neg_pass_gap)
        fallback_key = (n_ok, worst_gap, -float(eps))
        if fallback_best_key is None or fallback_key > fallback_best_key:
            fallback_best_key = fallback_key
            fallback_best_eps = float(eps)

        print(
            f"  eps={eps:.6f} | feasible={int(feasible)}"
            f" | pos(pass={pos_stats['pass_rate']:.4f}, min={pos_stats['min_ratio']:.4f})"
            f" | neg(pass={neg_stats['pass_rate']:.4f})"
        )

    if feasible_eps:
        best_eps = min(feasible_eps)
        selection_mode = "hard_constraints_satisfied_pick_smallest_eps"
    else:
        if fallback_best_eps is None:
            raise RuntimeError("No valid eps selected.")
        best_eps = float(fallback_best_eps)
        selection_mode = "fallback_best_effort_no_fully_feasible_eps"

    best_per_image = [
        _intersection_ratio_for_record(rec, eps=best_eps, min_samples=args.dbscan_min_samples)
        for rec in all_records
    ]
    best_pos_rows = [x for x in best_per_image if x["group"] == "pos"]
    best_neg_rows = [x for x in best_per_image if x["group"] == "neg"]
    best_pos_stats = _dataset_stats_from_rows(best_pos_rows, args.pass_ratio_threshold)
    best_neg_stats = _dataset_stats_from_rows(best_neg_rows, args.pass_ratio_threshold)
    best_overall_stats = _dataset_stats_from_rows(best_per_image, args.pass_ratio_threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    search_csv = args.output_dir / "param_search_results.csv"
    search_json = args.output_dir / "param_search_results.json"
    best_csv = args.output_dir / "best_eps_per_image_ratios.csv"
    best_json = args.output_dir / "best_eps_per_image_ratios.json"
    best_param_json = args.output_dir / "best_param.json"

    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        writer.writeheader()
        writer.writerows(search_rows)

    with open(search_json, "w", encoding="utf-8") as f:
        json.dump(search_rows, f, ensure_ascii=False, indent=2)

    with open(best_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(best_per_image[0].keys()))
        writer.writeheader()
        writer.writerows(best_per_image)

    with open(best_json, "w", encoding="utf-8") as f:
        json.dump(best_per_image, f, ensure_ascii=False, indent=2)

    best_payload = {
        "selection_mode": selection_mode,
        "recommended_eps": float(best_eps),
        "dbscan_min_samples": int(args.dbscan_min_samples),
        "grid_size": int(args.grid_size),
        "brightness_low_percentile": float(args.brightness_low_percentile),
        "brightness_high_percentile": float(args.brightness_high_percentile),
        "constraints": {
            "pass_ratio_threshold": float(args.pass_ratio_threshold),
            "pos_min_ratio_threshold": float(args.pos_min_ratio_threshold),
            "pos_pass_rate_threshold": float(args.pos_pass_rate_threshold),
            "neg_pass_rate_max": float(args.neg_pass_rate_max),
        },
        "n_feasible_eps": int(len(feasible_eps)),
        "feasible_eps": [float(x) for x in feasible_eps],
        "summary": {
            "pos": best_pos_stats,
            "neg": best_neg_stats,
            "all": best_overall_stats,
        },
        "datasets": {},
    }

    for ds in dataset_names:
        ds_rows = [x for x in best_per_image if x["dataset"] == ds]
        best_payload["datasets"][ds] = _dataset_stats_from_rows(ds_rows, args.pass_ratio_threshold)

    with open(best_param_json, "w", encoding="utf-8") as f:
        json.dump(best_payload, f, ensure_ascii=False, indent=2)

    for ds in dataset_names:
        ds_rows = [x for x in best_per_image if x["dataset"] == ds]
        if ds.startswith("pos:"):
            guides = [
                (args.pass_ratio_threshold, "#e63946", f"pass={args.pass_ratio_threshold:.2f}"),
                (args.pos_min_ratio_threshold, "#1d3557", f"pos min={args.pos_min_ratio_threshold:.2f}"),
            ]
        else:
            guides = [
                (args.neg_pass_rate_max, "#f4a261", f"neg pass max={args.neg_pass_rate_max:.2f}"),
            ]
        _plot_hist(
            rows=ds_rows,
            out_path=args.output_dir / f"hist_best_eps_{ds.replace(':', '_')}.png",
            title=f"{ds} | intersection area ratio @ eps={best_eps:.6f}",
            guide_lines=guides,
        )

    _plot_hist(
        rows=best_pos_rows,
        out_path=args.output_dir / "hist_best_eps_pos_all.png",
        title=f"POS all | intersection area ratio @ eps={best_eps:.6f}",
        guide_lines=[
            (args.pass_ratio_threshold, "#e63946", f"pass={args.pass_ratio_threshold:.2f}"),
            (args.pos_min_ratio_threshold, "#1d3557", f"pos min={args.pos_min_ratio_threshold:.2f}"),
        ],
    )
    _plot_hist(
        rows=best_neg_rows,
        out_path=args.output_dir / "hist_best_eps_neg_all.png",
        title=f"NEG all | intersection patch ratio @ eps={best_eps:.6f}",
        guide_lines=[
            (args.neg_pass_rate_max, "#f4a261", f"neg pass max={args.neg_pass_rate_max:.2f}"),
        ],
    )

    print("Done.")
    print(f"Selection mode: {selection_mode}")
    print(f"Recommended eps: {best_eps:.6f}")
    print(
        f"POS: pass_rate={best_pos_stats['pass_rate']:.4f},"
        f" min_ratio={best_pos_stats['min_ratio']:.4f}, mean_ratio={best_pos_stats['mean_ratio']:.4f}"
    )
    print(
        f"NEG: pass_rate={best_neg_stats['pass_rate']:.4f},"
        f" min_ratio={best_neg_stats['min_ratio']:.4f}, mean_ratio={best_neg_stats['mean_ratio']:.4f}"
    )
    print(f"Feasible eps count: {len(feasible_eps)}")
    print(f"Search CSV: {search_csv}")
    print(f"Best param JSON: {best_param_json}")


if __name__ == "__main__":
    main()
