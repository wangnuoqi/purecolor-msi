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

import numpy as np


IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


DEFAULT_PURE_DIR = THIS_DIR / "data" / "purecolor_new_blf"
DEFAULT_MIX_DIR = THIS_DIR / "data" / "mixcolor_new_blf"
DEFAULT_SELECTED_IMAGES = THIS_DIR / "step1 result" / "selected_images.json"
DEFAULT_THRESHOLD_JSON = THIS_DIR / "step1 result" / "threshold_search.json"
DEFAULT_STEP2_JSON = THIS_DIR / "step2 result" / "step2_rgbcoord_search.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "holdout result"


def read_image_lossless(path: Path) -> np.ndarray:
    try:
        import imageio.v3 as iio
    except Exception:  # pragma: no cover
        import imageio as iio
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected RGB-like image, got shape {img.shape} from {path}")
    if img.shape[-1] > 3:
        img = img[..., :3]
    return img


def collect_images(path: Path) -> List[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {path}")
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in IMG_SUFFIXES and p.is_file()])


def sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def patch_q_ratio(pixels_rgb: np.ndarray, eps: float = 1e-12) -> float:
    if pixels_rgb.shape[0] == 0:
        return 0.0
    pixels = pixels_rgb.astype(np.float64, copy=False)
    valid = np.linalg.norm(pixels, axis=1) > eps
    pixels = pixels[valid]
    if pixels.shape[0] == 0:
        return 0.0
    mean_vec = pixels.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0
    mean_dir = mean_vec / mean_norm
    projections = pixels @ mean_dir
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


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


def classify_image_from_pure_area_ratio(pure_area_ratio: float, image_pure_area_threshold: float) -> str:
    return "pure" if pure_area_ratio >= image_pure_area_threshold else "mix"


def split_holdout_paths(paths: Sequence[Path], training_names: set[str]) -> List[Path]:
    return [p for p in paths if p.name not in training_names]


def load_selected_training_names(path: Path) -> tuple[set[str], set[str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return set(obj["selected_pure_images"]), set(obj["selected_mix_images"])


def load_step1_threshold(path: Path) -> float:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return float(obj["best_threshold"]["threshold"])


def load_step2_params(path: Path) -> tuple[float, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    best = obj["best_result"]
    return float(best["dbscan_eps"]), int(best["dbscan_min_samples"])


def resolve_eval_params(
    threshold_json: Path,
    step2_json: Path,
    metric_threshold_override: float | None,
    dbscan_eps_override: float | None,
    dbscan_min_samples_override: int | None,
) -> tuple[float, float, int]:
    metric_threshold = (
        float(metric_threshold_override)
        if metric_threshold_override is not None
        else load_step1_threshold(threshold_json)
    )
    json_dbscan_eps, json_dbscan_min_samples = load_step2_params(step2_json)
    dbscan_eps = float(dbscan_eps_override) if dbscan_eps_override is not None else json_dbscan_eps
    dbscan_min_samples = (
        int(dbscan_min_samples_override)
        if dbscan_min_samples_override is not None
        else json_dbscan_min_samples
    )
    return metric_threshold, dbscan_eps, dbscan_min_samples


def print_progress(current: int, total: int, image_name: str) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(f"[holdout] [{bar}] {current}/{total} ({percent:5.1f}%) {image_name}", end=end, flush=True)


def evaluate_paths(
    image_paths: Sequence[Path],
    gt_label: str,
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    image_pure_area_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    start_index: int,
    total_count: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    index = start_index
    for image_path in image_paths:
        result = evaluate_single_image(
            image_path=image_path,
            metric_threshold=metric_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        pred_label = classify_image_from_pure_area_ratio(
            pure_area_ratio=float(result["pure_area_ratio"]),
            image_pure_area_threshold=image_pure_area_threshold,
        )
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "gt_label": gt_label,
                "pred_label": pred_label,
                "is_correct": int(pred_label == gt_label),
                "pure_area_ratio": float(result["pure_area_ratio"]),
                "threshold_patch_count": int(result["threshold_patch_count"]),
                "clustered_patch_count": int(result["clustered_patch_count"]),
                "total_patch_count": int(result["total_patch_count"]),
            }
        )
        index += 1
        print_progress(index, total_count, image_path.name)
    return rows


def summarize_rows(rows: Sequence[Dict[str, object]], gt_label: str | None = None) -> Dict[str, object]:
    if gt_label is None:
        selected = list(rows)
    else:
        selected = [row for row in rows if row["gt_label"] == gt_label]
    total = len(selected)
    correct = sum(int(row["is_correct"]) for row in selected)
    accuracy = float(correct / total) if total > 0 else 0.0
    return {
        "count": total,
        "correct": correct,
        "accuracy": accuracy,
    }


def write_rows_csv(rows: Sequence[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_name",
        "image_path",
        "gt_label",
        "pred_label",
        "is_correct",
        "pure_area_ratio",
        "threshold_patch_count",
        "clustered_patch_count",
        "total_patch_count",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_holdout_eval(
    pure_dir: Path,
    mix_dir: Path,
    selected_images_path: Path,
    threshold_json: Path,
    step2_json: Path,
    output_dir: Path,
    image_pure_area_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    metric_threshold_override: float | None = None,
    dbscan_eps_override: float | None = None,
    dbscan_min_samples_override: int | None = None,
) -> Path:
    pure_train_names, mix_train_names = load_selected_training_names(selected_images_path)
    metric_threshold, dbscan_eps, dbscan_min_samples = resolve_eval_params(
        threshold_json=threshold_json,
        step2_json=step2_json,
        metric_threshold_override=metric_threshold_override,
        dbscan_eps_override=dbscan_eps_override,
        dbscan_min_samples_override=dbscan_min_samples_override,
    )

    pure_holdout = split_holdout_paths(collect_images(pure_dir), pure_train_names)
    mix_holdout = split_holdout_paths(collect_images(mix_dir), mix_train_names)
    total_count = len(pure_holdout) + len(mix_holdout)

    rows: List[Dict[str, object]] = []
    rows.extend(
        evaluate_paths(
            pure_holdout,
            gt_label="pure",
            metric_threshold=metric_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            image_pure_area_threshold=image_pure_area_threshold,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
            start_index=0,
            total_count=total_count,
        )
    )
    rows.extend(
        evaluate_paths(
            mix_holdout,
            gt_label="mix",
            metric_threshold=metric_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            image_pure_area_threshold=image_pure_area_threshold,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
            start_index=len(pure_holdout),
            total_count=total_count,
        )
    )

    summary = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "selected_images_path": str(selected_images_path),
        "threshold_json": str(threshold_json),
        "step2_json": str(step2_json),
        "metric_threshold_override": metric_threshold_override,
        "dbscan_eps_override": dbscan_eps_override,
        "dbscan_min_samples_override": dbscan_min_samples_override,
        "metric_threshold": float(metric_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "holdout_split": {
            "pure_count": len(pure_holdout),
            "mix_count": len(mix_holdout),
            "total_count": total_count,
        },
        "holdout_pure": summarize_rows(rows, "pure"),
        "holdout_mix": summarize_rows(rows, "mix"),
        "holdout_overall": summarize_rows(rows, None),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "step1_step2_holdout_eval.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_rows_csv(rows, output_dir / "step1_step2_holdout_predictions.csv")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the fixed Step1 + Step2 pipeline on holdout images not used for training."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--selected_images_path", type=Path, default=DEFAULT_SELECTED_IMAGES)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--step2_json", type=Path, default=DEFAULT_STEP2_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--win_h", type=int, default=64)
    parser.add_argument("--win_w", type=int, default=64)
    parser.add_argument("--stride_h", type=int, default=32)
    parser.add_argument("--stride_w", type=int, default=32)
    parser.add_argument("--metric_threshold_override", type=float, default=None)
    parser.add_argument("--dbscan_eps_override", type=float, default=None)
    parser.add_argument("--dbscan_min_samples_override", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_holdout_eval(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        selected_images_path=args.selected_images_path,
        threshold_json=args.threshold_json,
        step2_json=args.step2_json,
        output_dir=args.output_dir,
        image_pure_area_threshold=args.image_pure_area_threshold,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        metric_threshold_override=args.metric_threshold_override,
        dbscan_eps_override=args.dbscan_eps_override,
        dbscan_min_samples_override=args.dbscan_min_samples_override,
    )
    print(f"Saved holdout eval to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
