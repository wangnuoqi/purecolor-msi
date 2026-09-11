#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/.runtime-cache")
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step1_qratio_hist import read_image_lossless, sliding_positions
from step1_qratio_l2norm_hist import patch_q_ratio_l2norm as patch_q_ratio


DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data/purecolor_new_blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data/mixcolor_new_blf")
DEFAULT_SELECTED_IMAGES = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/step1 result l2norm/selected_images.json")
DEFAULT_THRESHOLD_JSON = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/step1 threshold l2norm/threshold_search.json")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/step2 result l2norm")


def print_progress(current: int, total: int, eps: float, min_samples: int, score: float) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(
        f"[step2] [{bar}] {current}/{total} ({percent:5.1f}%) "
        f"eps={eps:.3f} min_samples={min_samples} score={score:.6f}",
        end=end,
        flush=True,
    )


def patch_rgb_ratio_coord(pixels_rgb: np.ndarray) -> np.ndarray:
    if pixels_rgb.shape[0] == 0:
        return np.zeros((2,), dtype=np.float64)
    pixels = pixels_rgb.astype(np.float64, copy=False)
    denom = pixels.sum(axis=1, keepdims=True)
    safe = np.where(denom > 0.0, denom, 1.0)
    feat = np.empty((pixels.shape[0], 2), dtype=np.float64)
    feat[:, 0] = pixels[:, 0] / safe[:, 0]
    feat[:, 1] = pixels[:, 1] / safe[:, 0]
    feat[denom[:, 0] <= 0.0] = 0.0
    return feat.mean(axis=0)


def extract_patch_metrics(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]]:
    h, w = img.shape[:2]
    ys = sliding_positions(h, win_h, stride_h)
    xs = sliding_positions(w, win_w, stride_w)

    q_ratios: List[float] = []
    rgb_ratio_points: List[np.ndarray] = []
    patch_bboxes: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = img[y0i:y1, x0i:x1, :3]
            pixels = patch.reshape(-1, 3)
            q_ratios.append(patch_q_ratio(pixels))
            rgb_ratio_points.append(patch_rgb_ratio_coord(pixels))
            patch_bboxes.append((x0i, y0i, x1, y1))
    return (
        np.asarray(q_ratios, dtype=np.float64),
        np.asarray(rgb_ratio_points, dtype=np.float64),
        patch_bboxes,
    )


def dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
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


def largest_cluster_indices(labels: np.ndarray) -> np.ndarray:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0,), dtype=int)
    counts = np.bincount(valid)
    largest_label = int(np.argmax(counts))
    return np.where(labels == largest_label)[0]


def pixel_coverage_mask(
    image_shape: Sequence[int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_indices: Sequence[int],
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    pixel_mask = np.zeros((h, w), dtype=bool)
    for idx in selected_patch_indices:
        if idx < 0 or idx >= len(patch_bboxes):
            continue
        x0, y0, x1, y1 = patch_bboxes[int(idx)]
        pixel_mask[y0:y1, x0:x1] = True
    return pixel_mask


def evaluate_single_image(
    image_path: Path,
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Dict[str, float]:
    img = read_image_lossless(image_path)
    q_ratios, rgb_points, patch_bboxes = extract_patch_metrics(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    threshold_idx = np.where(q_ratios <= metric_threshold)[0]
    threshold_points = rgb_points[threshold_idx] if threshold_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
    cluster_labels = dbscan_labels(threshold_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_local_idx = largest_cluster_indices(cluster_labels)
    clustered_patch_idx = threshold_idx[largest_local_idx] if largest_local_idx.size > 0 else np.empty((0,), dtype=int)
    pure_pixel_mask = pixel_coverage_mask(img.shape[:2], patch_bboxes, clustered_patch_idx.tolist())
    pure_area = float(np.sum(pure_pixel_mask))
    total_area = float(int(img.shape[0]) * int(img.shape[1]))
    pure_area_ratio = pure_area / total_area if total_area > 0 else 0.0
    return {
        "pure_area_ratio": pure_area_ratio,
        "threshold_patch_count": int(threshold_idx.size),
        "clustered_patch_count": int(clustered_patch_idx.size),
        "total_patch_count": int(q_ratios.size),
    }


def build_image_cache(
    image_paths: Sequence[Path],
    metric_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> List[Dict[str, object]]:
    cache: List[Dict[str, object]] = []
    total = len(image_paths)
    for idx, image_path in enumerate(image_paths, start=1):
        img = read_image_lossless(image_path)
        q_ratios, rgb_points, patch_bboxes = extract_patch_metrics(
            img=img,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        threshold_idx = np.where(q_ratios <= metric_threshold)[0]
        threshold_points = rgb_points[threshold_idx] if threshold_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
        cache.append(
            {
                "image_name": image_path.name,
                "image_shape": img.shape[:2],
                "patch_bboxes": patch_bboxes,
                "threshold_idx": threshold_idx,
                "threshold_points": threshold_points,
                "total_patch_count": int(q_ratios.size),
            }
        )
        if idx % 10 == 0 or idx == total:
            print(f"[cache] prepared {idx}/{total} images", flush=True)
    return cache


def evaluate_cached_image(
    cached: Dict[str, object],
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> Dict[str, float]:
    threshold_idx = np.asarray(cached["threshold_idx"], dtype=int)
    threshold_points = np.asarray(cached["threshold_points"], dtype=np.float64)
    patch_bboxes = cached["patch_bboxes"]
    image_shape = cached["image_shape"]

    cluster_labels = dbscan_labels(threshold_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_local_idx = largest_cluster_indices(cluster_labels)
    clustered_patch_idx = threshold_idx[largest_local_idx] if largest_local_idx.size > 0 else np.empty((0,), dtype=int)
    pure_pixel_mask = pixel_coverage_mask(image_shape, patch_bboxes, clustered_patch_idx.tolist())
    pure_area = float(np.sum(pure_pixel_mask))
    total_area = float(int(image_shape[0]) * int(image_shape[1]))
    pure_area_ratio = pure_area / total_area if total_area > 0 else 0.0
    return {
        "pure_area_ratio": pure_area_ratio,
        "threshold_patch_count": int(threshold_idx.size),
        "clustered_patch_count": int(clustered_patch_idx.size),
        "total_patch_count": int(cached["total_patch_count"]),
    }


def summarize_area_gap(pure_ratios: np.ndarray, mix_ratios: np.ndarray) -> Dict[str, float]:
    pure = np.asarray(pure_ratios, dtype=np.float64).reshape(-1)
    mix = np.asarray(mix_ratios, dtype=np.float64).reshape(-1)
    if pure.size == 0 or mix.size == 0:
        raise ValueError("pure_ratios and mix_ratios must both be non-empty")
    pure_mean = float(pure.mean())
    mix_mean = float(mix.mean())
    return {
        "pure_area_ratio_mean": pure_mean,
        "mix_area_ratio_mean": mix_mean,
        "pure_area_ratio_median": float(np.median(pure)),
        "mix_area_ratio_median": float(np.median(mix)),
        "score": pure_mean - mix_mean,
    }


def load_selected_image_names(path: Path) -> tuple[List[str], List[str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return list(obj["selected_pure_images"]), list(obj["selected_mix_images"])


def load_metric_threshold(path: Path) -> float:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return float(obj["best_threshold"]["threshold"])


def resolve_paths(root: Path, names: Sequence[str]) -> List[Path]:
    paths = [root / name for name in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} selected images. Examples: {missing[:10]}")
    return paths


def search_step2(
    pure_cache: Sequence[Dict[str, object]],
    mix_cache: Sequence[Dict[str, object]],
    metric_threshold: float,
    eps_values: Sequence[float],
    min_samples_values: Sequence[int],
) -> tuple[List[Dict[str, float]], Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    best_row: Dict[str, float] | None = None
    total_jobs = len(eps_values) * len(min_samples_values)
    job_idx = 0

    for eps in eps_values:
        for min_samples in min_samples_values:
            job_idx += 1
            pure_ratios = [
                evaluate_cached_image(cached, eps, min_samples)["pure_area_ratio"]
                for cached in pure_cache
            ]
            mix_ratios = [
                evaluate_cached_image(cached, eps, min_samples)["pure_area_ratio"]
                for cached in mix_cache
            ]

            pure_arr = np.asarray(pure_ratios, dtype=np.float64)
            mix_arr = np.asarray(mix_ratios, dtype=np.float64)
            summary = summarize_area_gap(pure_arr, mix_arr)
            row: Dict[str, float] = {
                "dbscan_eps": float(eps),
                "dbscan_min_samples": int(min_samples),
                "metric_threshold": float(metric_threshold),
                "score": float(summary["score"]),
                "pure_area_ratio_mean": float(summary["pure_area_ratio_mean"]),
                "mix_area_ratio_mean": float(summary["mix_area_ratio_mean"]),
                "pure_area_ratio_median": float(summary["pure_area_ratio_median"]),
                "mix_area_ratio_median": float(summary["mix_area_ratio_median"]),
            }
            rows.append(row)
            if best_row is None or row["score"] > best_row["score"]:
                best_row = row
            print_progress(
                current=job_idx,
                total=total_jobs,
                eps=float(eps),
                min_samples=int(min_samples),
                score=float(row["score"]),
            )

    assert best_row is not None
    return rows, best_row


def write_results_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dbscan_eps",
        "dbscan_min_samples",
        "metric_threshold",
        "score",
        "pure_area_ratio_mean",
        "mix_area_ratio_mean",
        "pure_area_ratio_median",
        "mix_area_ratio_median",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    eps_values = sorted({float(row["dbscan_eps"]) for row in rows})
    ms_values = sorted({int(row["dbscan_min_samples"]) for row in rows})
    grid = np.zeros((len(ms_values), len(eps_values)), dtype=np.float64)
    eps_to_idx = {v: i for i, v in enumerate(eps_values)}
    ms_to_idx = {v: i for i, v in enumerate(ms_values)}
    for row in rows:
        grid[ms_to_idx[int(row["dbscan_min_samples"])], eps_to_idx[float(row["dbscan_eps"])]] = float(row["score"])

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=180)
    im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(eps_values)))
    ax.set_xticklabels([f"{v:.3f}" for v in eps_values], rotation=45, ha="right")
    ax.set_yticks(range(len(ms_values)))
    ax.set_yticklabels([str(v) for v in ms_values])
    ax.set_xlabel("DBSCAN eps")
    ax.set_ylabel("DBSCAN min_samples")
    ax.set_title("Step2 RGB Coord Grid Search Score")
    fig.colorbar(im, ax=ax, label="score = pure_keep - mix_keep")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_step2_search(
    pure_dir: Path,
    mix_dir: Path,
    selected_images_path: Path,
    threshold_json: Path,
    output_dir: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    eps_min: float,
    eps_max: float,
    eps_step: float,
    min_samples_min: int,
    min_samples_max: int,
    min_samples_step: int,
) -> Path:
    metric_threshold = load_metric_threshold(threshold_json)
    pure_names, mix_names = load_selected_image_names(selected_images_path)
    pure_paths = resolve_paths(pure_dir, pure_names)
    mix_paths = resolve_paths(mix_dir, mix_names)
    print("[cache] building pure image cache", flush=True)
    pure_cache = build_image_cache(
        pure_paths,
        metric_threshold=metric_threshold,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    print("[cache] building mix image cache", flush=True)
    mix_cache = build_image_cache(
        mix_paths,
        metric_threshold=metric_threshold,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )

    eps_values = np.arange(eps_min, eps_max + 1e-12, eps_step, dtype=np.float64)
    min_samples_values = list(range(min_samples_min, min_samples_max + 1, min_samples_step))
    rows, best_row = search_step2(
        pure_cache=pure_cache,
        mix_cache=mix_cache,
        metric_threshold=metric_threshold,
        eps_values=eps_values,
        min_samples_values=min_samples_values,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "selected_images_path": str(selected_images_path),
        "threshold_json": str(threshold_json),
        "feature_key": "rgb_coord",
        "metric_threshold": float(metric_threshold),
        "score_rule": "maximize mean(pure_area_ratio on pure train images) - mean(pure_area_ratio on mix train images)",
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "eps_min": float(eps_min),
        "eps_max": float(eps_max),
        "eps_step": float(eps_step),
        "min_samples_min": int(min_samples_min),
        "min_samples_max": int(min_samples_max),
        "min_samples_step": int(min_samples_step),
        "best_result": best_row,
    }
    json_path = output_dir / "step2_rgbcoord_search.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_results_csv(rows, output_dir / "step2_rgbcoord_search.csv")
    plot_results(rows, output_dir / "step2_rgbcoord_search_heatmap.png")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step2 RGB coord grid search on top of the Step1 q-ratio threshold."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--selected_images_path", type=Path, default=DEFAULT_SELECTED_IMAGES)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--win_h", type=int, default=64)
    parser.add_argument("--win_w", type=int, default=64)
    parser.add_argument("--stride_h", type=int, default=32)
    parser.add_argument("--stride_w", type=int, default=32)
    parser.add_argument("--eps_min", type=float, default=0.001)
    parser.add_argument("--eps_max", type=float, default=0.02)
    parser.add_argument("--eps_step", type=float, default=0.001)
    parser.add_argument("--min_samples_min", type=int, default=2)
    parser.add_argument("--min_samples_max", type=int, default=10)
    parser.add_argument("--min_samples_step", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_step2_search(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        selected_images_path=args.selected_images_path,
        threshold_json=args.threshold_json,
        output_dir=args.output_dir,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        eps_min=args.eps_min,
        eps_max=args.eps_max,
        eps_step=args.eps_step,
        min_samples_min=args.min_samples_min,
        min_samples_max=args.min_samples_max,
        min_samples_step=args.min_samples_step,
    )
    print(f"Saved step2 search to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
