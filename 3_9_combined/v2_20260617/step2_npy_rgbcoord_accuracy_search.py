#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
_CACHE_ROOT = THIS_DIR / ".runtime-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step1_npy_threshold_search import (
    DEFAULT_FILE_LIST_CSV,
    DEFAULT_NPY_DIR,
    load_npy_rgb,
    load_training_file_list_paths,
    patch_q_ratio,
    sliding_positions,
)


DEFAULT_THRESHOLD_JSON = THIS_DIR / "step1result" / "threshold_search.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "step2result"
MIN_VALID_CLASS_ACCURACY = 0.5


def load_metric_threshold(path: Path) -> float:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return float(obj["best_threshold"]["threshold"])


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
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected HxWx3 image, got shape {img.shape}")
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
        img = load_npy_rgb(image_path)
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


def summarize_accuracy_search(
    pure_area_ratios: Sequence[float],
    mix_area_ratios: Sequence[float],
    image_pure_area_threshold: float,
) -> Dict[str, float]:
    pure_arr = np.asarray(pure_area_ratios, dtype=np.float64)
    mix_arr = np.asarray(mix_area_ratios, dtype=np.float64)
    if pure_arr.size == 0 or mix_arr.size == 0:
        raise ValueError("pure_area_ratios and mix_area_ratios must both be non-empty")

    pure_pred_is_pure = pure_arr >= image_pure_area_threshold
    mix_pred_is_mix = mix_arr < image_pure_area_threshold
    pure_correct = int(np.sum(pure_pred_is_pure))
    mix_correct = int(np.sum(mix_pred_is_mix))
    pure_total = int(pure_arr.size)
    mix_total = int(mix_arr.size)
    pure_accuracy = float(pure_correct / pure_total)
    mix_accuracy = float(mix_correct / mix_total)
    total = pure_total + mix_total

    return {
        "pure_accuracy": pure_accuracy,
        "mix_accuracy": mix_accuracy,
        "accuracy_sum": float(pure_accuracy + mix_accuracy),
        "overall_accuracy": float((pure_correct + mix_correct) / total),
        "meets_class_accuracy_constraint": bool(
            pure_accuracy > MIN_VALID_CLASS_ACCURACY and mix_accuracy > MIN_VALID_CLASS_ACCURACY
        ),
        "pure_correct": pure_correct,
        "pure_total": pure_total,
        "mix_correct": mix_correct,
        "mix_total": mix_total,
        "pure_area_ratio_mean": float(pure_arr.mean()),
        "mix_area_ratio_mean": float(mix_arr.mean()),
        "pure_area_ratio_median": float(np.median(pure_arr)),
        "mix_area_ratio_median": float(np.median(mix_arr)),
    }


def print_progress(current: int, total: int, eps: float, min_samples: int, score: float) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(
        f"[step2-accuracy] [{bar}] {current}/{total} ({percent:5.1f}%) "
        f"eps={eps:.3f} min_samples={min_samples} accuracy_sum={score:.6f}",
        end=end,
        flush=True,
    )


def is_better_result(row: Dict[str, float], best_row: Dict[str, float] | None) -> bool:
    row_valid = bool(row.get("meets_class_accuracy_constraint", False))
    best_valid = bool(best_row.get("meets_class_accuracy_constraint", False)) if best_row is not None else False
    if not row_valid:
        return False
    if not best_valid:
        return True
    if best_row is None:
        return True
    keys = (
        "accuracy_sum",
        "overall_accuracy",
        "pure_accuracy",
        "mix_accuracy",
        "dbscan_eps",
    )
    for key in keys:
        left = float(row[key])
        right = float(best_row[key])
        if left > right:
            return True
        if left < right:
            return False
    return int(row["dbscan_min_samples"]) < int(best_row["dbscan_min_samples"])


def search_step2_accuracy(
    pure_cache: Sequence[Dict[str, object]],
    mix_cache: Sequence[Dict[str, object]],
    metric_threshold: float,
    image_pure_area_threshold: float,
    eps_values: Sequence[float],
    min_samples_values: Sequence[int],
) -> tuple[List[Dict[str, float]], Dict[str, float] | None]:
    rows: List[Dict[str, float]] = []
    best_row: Dict[str, float] | None = None
    total_jobs = len(eps_values) * len(min_samples_values)
    job_idx = 0

    for eps in eps_values:
        for min_samples in min_samples_values:
            job_idx += 1
            pure_arr = np.asarray(
                [evaluate_cached_image(cached, eps, min_samples)["pure_area_ratio"] for cached in pure_cache],
                dtype=np.float64,
            )
            mix_arr = np.asarray(
                [evaluate_cached_image(cached, eps, min_samples)["pure_area_ratio"] for cached in mix_cache],
                dtype=np.float64,
            )
            summary = summarize_accuracy_search(
                pure_area_ratios=pure_arr,
                mix_area_ratios=mix_arr,
                image_pure_area_threshold=image_pure_area_threshold,
            )
            row: Dict[str, float] = {
                "dbscan_eps": float(eps),
                "dbscan_min_samples": int(min_samples),
                "metric_threshold": float(metric_threshold),
                "image_pure_area_threshold": float(image_pure_area_threshold),
                **summary,
            }
            rows.append(row)
            if is_better_result(row, best_row):
                best_row = row
            print_progress(job_idx, total_jobs, float(eps), int(min_samples), float(row["accuracy_sum"]))

    return rows, best_row


def write_results_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dbscan_eps",
        "dbscan_min_samples",
        "metric_threshold",
        "image_pure_area_threshold",
        "meets_class_accuracy_constraint",
        "accuracy_sum",
        "overall_accuracy",
        "pure_accuracy",
        "mix_accuracy",
        "pure_correct",
        "pure_total",
        "mix_correct",
        "mix_total",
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
        grid[ms_to_idx[int(row["dbscan_min_samples"])], eps_to_idx[float(row["dbscan_eps"])]] = float(
            row["accuracy_sum"]
        )

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=180)
    im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(eps_values)))
    ax.set_xticklabels([f"{v:.3f}" for v in eps_values], rotation=45, ha="right")
    ax.set_yticks(range(len(ms_values)))
    ax.set_yticklabels([str(v) for v in ms_values])
    ax.set_xlabel("DBSCAN eps")
    ax.set_ylabel("DBSCAN min_samples")
    ax.set_title("Step2 NPY RGB Coord Accuracy Search")
    fig.colorbar(im, ax=ax, label="accuracy_sum = pure_accuracy + mix_accuracy")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_step2_accuracy_search(
    training_file_list_csv: Path,
    npy_dir: Path,
    threshold_json: Path,
    output_dir: Path,
    image_pure_area_threshold: float,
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
    limit_per_class: int = 50,
) -> Path:
    metric_threshold = load_metric_threshold(threshold_json)
    pure_paths, mix_paths, file_list_summary = load_training_file_list_paths(
        file_list_csv=training_file_list_csv,
        npy_dir=npy_dir,
        limit_per_class=limit_per_class,
    )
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
    rows, best_row = search_step2_accuracy(
        pure_cache=pure_cache,
        mix_cache=mix_cache,
        metric_threshold=metric_threshold,
        image_pure_area_threshold=image_pure_area_threshold,
        eps_values=eps_values,
        min_samples_values=min_samples_values,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "npy_dir": str(npy_dir),
        "training_file_list_csv": str(training_file_list_csv),
        "training_file_list_summary": file_list_summary,
        "threshold_json": str(threshold_json),
        "feature_key": "rgb_coord",
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "score_rule": "maximize pure_accuracy + mix_accuracy on selected train images",
        "valid_result_rule": (
            f"pure_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f} and "
            f"mix_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f}"
        ),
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
        "valid_result_found": best_row is not None,
        "best_result": best_row,
    }
    json_path = output_dir / "step2_rgbcoord_accuracy_search.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_results_csv(rows, output_dir / "step2_rgbcoord_accuracy_search.csv")
    plot_results(rows, output_dir / "step2_rgbcoord_accuracy_search_heatmap.png")
    if best_row is None:
        raise ValueError(
            f"No valid Step2 parameter set found: require pure_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f} "
            f"and mix_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f}. Saved all searched rows to: {json_path}"
        )
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step2 NPY RGB coord grid search by maximizing pure_accuracy + mix_accuracy."
    )
    parser.add_argument("--training_file_list_csv", type=Path, default=DEFAULT_FILE_LIST_CSV)
    parser.add_argument("--npy_dir", type=Path, default=DEFAULT_NPY_DIR)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit_per_class", type=int, default=50)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--win_h", type=int, default=72)
    parser.add_argument("--win_w", type=int, default=72)
    parser.add_argument("--stride_h", type=int, default=36)
    parser.add_argument("--stride_w", type=int, default=36)
    parser.add_argument("--eps_min", type=float, default=0.001)
    parser.add_argument("--eps_max", type=float, default=0.02)
    parser.add_argument("--eps_step", type=float, default=0.001)
    parser.add_argument("--min_samples_min", type=int, default=2)
    parser.add_argument("--min_samples_max", type=int, default=10)
    parser.add_argument("--min_samples_step", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_step2_accuracy_search(
        training_file_list_csv=args.training_file_list_csv,
        npy_dir=args.npy_dir,
        threshold_json=args.threshold_json,
        output_dir=args.output_dir,
        image_pure_area_threshold=args.image_pure_area_threshold,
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
        limit_per_class=args.limit_per_class,
    )
    print(f"Saved step2 accuracy search to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
