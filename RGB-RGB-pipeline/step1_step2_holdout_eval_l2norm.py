#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/.runtime-cache")
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))

import numpy as np

from step1_qratio_l2norm_hist import patch_q_ratio_l2norm
from step1_step2_holdout_eval import (
    IMG_SUFFIXES,
    classify_image_from_pure_area_ratio,
    collect_images,
    dbscan_labels,
    largest_cluster_indices,
    pixel_coverage_mask,
    read_image_lossless,
    sliding_positions,
)
from step2_rgbcoord_search import patch_rgb_ratio_coord


THIS_DIR = Path(__file__).resolve().parent
L2_RESULT_DIR = THIS_DIR / "l2norm_result"
DEFAULT_PURE_DIR = THIS_DIR / "data" / "purecolor_new_blf"
DEFAULT_MIX_DIR = THIS_DIR / "data" / "mixcolor_new_blf"
DEFAULT_SELECTED_IMAGES = L2_RESULT_DIR / "step1 result l2norm" / "selected_images.json"
DEFAULT_THRESHOLD_JSON = L2_RESULT_DIR / "step1 threshold l2norm" / "threshold_search.json"
DEFAULT_STEP2_JSON = L2_RESULT_DIR / "step2 accuracy result l2norm" / "step2_rgbcoord_accuracy_search.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "holdout result l2norm"
DEFAULT_HOLDOUT_FILE_LIST_CSV = Path("/mnt/d/nuoqi/Pure-Color/visualize_stage2_size3_p1_holdout_file_list_rgb_matched.csv")


def extract_patch_metrics_l2norm(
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
            q_ratios.append(patch_q_ratio_l2norm(pixels))
            rgb_ratio_points.append(patch_rgb_ratio_coord(pixels))
            patch_bboxes.append((x0i, y0i, x1, y1))
    return (
        np.asarray(q_ratios, dtype=np.float64),
        np.asarray(rgb_ratio_points, dtype=np.float64),
        patch_bboxes,
    )


def evaluate_single_image_l2norm(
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
    q_ratios, rgb_points, patch_bboxes = extract_patch_metrics_l2norm(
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


def split_holdout_paths(paths: Sequence[Path], training_names: set[str]) -> List[Path]:
    return [p for p in paths if p.name not in training_names]


def load_selected_training_names(path: Path) -> tuple[set[str], set[str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return set(obj["selected_pure_images"]), set(obj["selected_mix_images"])


def rgb_png_name_from_file_list_name(file_name: str) -> str:
    base = Path(file_name).name
    prefix = base.split("_", 1)[0]
    if not prefix:
        raise ValueError(f"Cannot parse RGB image prefix from file_name: {file_name!r}")
    return f"{prefix}.png"


def find_rgb_image_path(image_name: str, preferred_dir: Path, fallback_dir: Path) -> tuple[Path, bool]:
    preferred = preferred_dir / image_name
    if preferred.exists():
        return preferred, False
    fallback = fallback_dir / image_name
    if fallback.exists():
        return fallback, True
    raise FileNotFoundError(f"Missing RGB image {image_name!r} in {preferred_dir} and {fallback_dir}")


def load_holdout_file_list_paths(
    file_list_csv: Path,
    pure_dir: Path,
    mix_dir: Path,
) -> tuple[List[Path], List[Path], Dict[str, int]]:
    pure_paths: List[Path] = []
    mix_paths: List[Path] = []
    cross_dir_resolved_count = 0
    missing: List[str] = []

    with file_list_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "file_name"}
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing columns in {file_list_csv}: {sorted(missing_columns)}")

        for row_idx, row in enumerate(reader, start=2):
            dataset = str(row["dataset"]).strip().lower()
            image_name = rgb_png_name_from_file_list_name(str(row["file_name"]))
            try:
                if dataset == "pure":
                    image_path, used_fallback = find_rgb_image_path(image_name, pure_dir, mix_dir)
                    pure_paths.append(image_path)
                elif dataset == "mix":
                    image_path, used_fallback = find_rgb_image_path(image_name, mix_dir, pure_dir)
                    mix_paths.append(image_path)
                else:
                    raise ValueError(f"Unsupported dataset value at row {row_idx}: {row['dataset']!r}")
            except FileNotFoundError:
                missing.append(f"row {row_idx}: dataset={dataset}, image={image_name}")
                continue
            if used_fallback:
                cross_dir_resolved_count += 1

    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} RGB images from file list. Examples: {missing[:10]}")
    return pure_paths, mix_paths, {
        "pure_count": len(pure_paths),
        "mix_count": len(mix_paths),
        "cross_dir_resolved_count": cross_dir_resolved_count,
    }


def load_step1_threshold(path: Path) -> float:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return float(obj["best_threshold"]["threshold"])


def load_step2_config(path: Path) -> tuple[float, int, float, int, int, int, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    best = obj["best_result"]
    return (
        float(best["dbscan_eps"]),
        int(best["dbscan_min_samples"]),
        float(obj.get("image_pure_area_threshold", 0.6)),
        int(obj.get("win_h", 64)),
        int(obj.get("win_w", 64)),
        int(obj.get("stride_h", 32)),
        int(obj.get("stride_w", 32)),
    )


def print_progress(current: int, total: int, image_name: str) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(f"[holdout-l2norm] [{bar}] {current}/{total} ({percent:5.1f}%) {image_name}", end=end, flush=True)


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
        result = evaluate_single_image_l2norm(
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
    selected = list(rows) if gt_label is None else [row for row in rows if row["gt_label"] == gt_label]
    total = len(selected)
    correct = sum(int(row["is_correct"]) for row in selected)
    pure_area_values = np.asarray([float(row["pure_area_ratio"]) for row in selected], dtype=np.float64)
    return {
        "count": total,
        "correct": correct,
        "accuracy": float(correct / total) if total > 0 else 0.0,
        "pure_area_ratio_mean": float(pure_area_values.mean()) if pure_area_values.size else 0.0,
        "pure_area_ratio_median": float(np.median(pure_area_values)) if pure_area_values.size else 0.0,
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


def run_holdout_eval_l2norm(
    pure_dir: Path,
    mix_dir: Path,
    selected_images_path: Path,
    holdout_file_list_csv: Path | None,
    threshold_json: Path,
    step2_json: Path,
    output_dir: Path,
    image_pure_area_threshold: float | None,
    win_h: int | None,
    win_w: int | None,
    stride_h: int | None,
    stride_w: int | None,
) -> Path:
    metric_threshold = load_step1_threshold(threshold_json)
    (
        dbscan_eps,
        dbscan_min_samples,
        step2_image_pure_area_threshold,
        step2_win_h,
        step2_win_w,
        step2_stride_h,
        step2_stride_w,
    ) = load_step2_config(step2_json)
    final_image_pure_area_threshold = (
        float(image_pure_area_threshold) if image_pure_area_threshold is not None else step2_image_pure_area_threshold
    )
    final_win_h = int(win_h if win_h is not None else step2_win_h)
    final_win_w = int(win_w if win_w is not None else step2_win_w)
    final_stride_h = int(stride_h if stride_h is not None else step2_stride_h)
    final_stride_w = int(stride_w if stride_w is not None else step2_stride_w)

    file_list_summary = None
    if holdout_file_list_csv is not None:
        pure_holdout, mix_holdout, file_list_summary = load_holdout_file_list_paths(
            holdout_file_list_csv,
            pure_dir=pure_dir,
            mix_dir=mix_dir,
        )
    else:
        pure_train_names, mix_train_names = load_selected_training_names(selected_images_path)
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
            image_pure_area_threshold=final_image_pure_area_threshold,
            win_h=final_win_h,
            win_w=final_win_w,
            stride_h=final_stride_h,
            stride_w=final_stride_w,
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
            image_pure_area_threshold=final_image_pure_area_threshold,
            win_h=final_win_h,
            win_w=final_win_w,
            stride_h=final_stride_h,
            stride_w=final_stride_w,
            start_index=len(pure_holdout),
            total_count=total_count,
        )
    )

    summary = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "selected_images_path": str(selected_images_path),
        "holdout_file_list_csv": str(holdout_file_list_csv) if holdout_file_list_csv is not None else None,
        "holdout_file_list_summary": file_list_summary,
        "threshold_json": str(threshold_json),
        "step2_json": str(step2_json),
        "metric_name": "patch_q_ratio_l2norm_normalized_rgb_projection",
        "metric_threshold": float(metric_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "image_pure_area_threshold": float(final_image_pure_area_threshold),
        "win_h": int(final_win_h),
        "win_w": int(final_win_w),
        "stride_h": int(final_stride_h),
        "stride_w": int(final_stride_w),
        "holdout_pure": summarize_rows(rows, "pure"),
        "holdout_mix": summarize_rows(rows, "mix"),
        "holdout_overall": summarize_rows(rows, None),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "step1_step2_holdout_eval_l2norm.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_rows_csv(rows, output_dir / "step1_step2_holdout_predictions_l2norm.csv")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate fixed Step1 + Step2 on holdout images using L2-normalized Step1 q-ratio."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--selected_images_path", type=Path, default=DEFAULT_SELECTED_IMAGES)
    parser.add_argument("--holdout_file_list_csv", type=Path, default=DEFAULT_HOLDOUT_FILE_LIST_CSV)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--step2_json", type=Path, default=DEFAULT_STEP2_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=None)
    parser.add_argument("--win_h", type=int, default=None)
    parser.add_argument("--win_w", type=int, default=None)
    parser.add_argument("--stride_h", type=int, default=None)
    parser.add_argument("--stride_w", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_holdout_eval_l2norm(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        selected_images_path=args.selected_images_path,
        holdout_file_list_csv=args.holdout_file_list_csv,
        threshold_json=args.threshold_json,
        step2_json=args.step2_json,
        output_dir=args.output_dir,
        image_pure_area_threshold=args.image_pure_area_threshold,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    print(f"Saved L2 holdout eval to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
