#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/.runtime-cache")
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import numpy as np

from step1_qratio_l2norm_hist import patch_q_ratio_l2norm
from step2_rgbcoord_search import (
    dbscan_labels,
    largest_cluster_indices,
    patch_rgb_ratio_coord,
    pixel_coverage_mask,
)
from step1_step2_holdout_eval import classify_image_from_pure_area_ratio, read_image_lossless, sliding_positions
from visualize_step1_step2_cases import (
    build_rank_aligned_jpg_map,
    draw_case_panel,
    find_image_path,
    infer_gt_label_from_path,
    load_display_image_from_jpg,
    load_metric_threshold,
    load_preset_prediction_names,
    load_step2_params,
    normalize_for_display,
)


THIS_DIR = Path(__file__).resolve().parent
L2_RESULT_DIR = THIS_DIR / "l2norm_result"
DEFAULT_PURE_DIR = THIS_DIR / "data" / "purecolor_new_blf"
DEFAULT_MIX_DIR = THIS_DIR / "data" / "mixcolor_new_blf"
DEFAULT_DOWNSAMPLE_DIR = THIS_DIR / "data" / "downsample_x8"
DEFAULT_JPG_DIR = THIS_DIR / "data" / "JPG"
DEFAULT_SELECTED_IMAGES = L2_RESULT_DIR / "step1 result l2norm" / "selected_images.json"
DEFAULT_THRESHOLD_JSON = L2_RESULT_DIR / "step1 threshold l2norm" / "threshold_search.json"
DEFAULT_STEP2_JSON = L2_RESULT_DIR / "step2 accuracy result l2norm" / "step2_rgbcoord_accuracy_search.json"
DEFAULT_HOLDOUT_EVAL_JSON = THIS_DIR / "holdout result l2norm" / "step1_step2_holdout_eval_l2norm.json"
DEFAULT_PREDICTIONS_CSV = THIS_DIR / "holdout result l2norm" / "step1_step2_holdout_predictions_l2norm.csv"
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/3_9_combined/v2_20260617/viscompare_wo_l2norm/w_l2")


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


def evaluate_case_l2norm(
    image_path: Path,
    jpg_dir: Path,
    rank_aligned_jpg_map: Dict[str, Path],
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    image_pure_area_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Dict[str, object]:
    img = read_image_lossless(image_path)
    q_ratios, rgb_points, patch_bboxes = extract_patch_metrics_l2norm(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    disp_img = load_display_image_from_jpg(
        image_path.name,
        jpg_dir,
        img.shape[:2],
        rank_aligned_jpg_map=rank_aligned_jpg_map,
    )
    if disp_img is None:
        disp_img = normalize_for_display(img, gamma=2.2)

    step1_idx = np.where(q_ratios <= metric_threshold)[0]
    step1_points = rgb_points[step1_idx] if step1_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
    cluster_labels = dbscan_labels(step1_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_local_idx = largest_cluster_indices(cluster_labels)
    step2_idx = step1_idx[largest_local_idx] if largest_local_idx.size > 0 else np.empty((0,), dtype=int)

    step1_mask = pixel_coverage_mask(img.shape[:2], patch_bboxes, step1_idx.tolist())
    step2_mask = pixel_coverage_mask(img.shape[:2], patch_bboxes, step2_idx.tolist())
    pure_area_ratio = float(np.sum(step2_mask)) / float(img.shape[0] * img.shape[1]) if img.size else 0.0
    pred_label = classify_image_from_pure_area_ratio(pure_area_ratio, image_pure_area_threshold)
    return {
        "image_path": str(image_path),
        "image_name": image_path.name,
        "gt_label": infer_gt_label_from_path(image_path),
        "pred_label": pred_label,
        "disp_img": disp_img,
        "q_ratios": q_ratios,
        "step1_idx": step1_idx,
        "step1_points": step1_points,
        "step2_idx": step2_idx,
        "step2_points": step1_points[largest_local_idx] if largest_local_idx.size > 0 else np.zeros((0, 2), dtype=np.float64),
        "step1_mask": step1_mask,
        "step2_mask": step2_mask,
        "pure_area_ratio": pure_area_ratio,
        "threshold_patch_count": int(step1_idx.size),
        "clustered_patch_count": int(step2_idx.size),
        "total_patch_count": int(q_ratios.size),
        "metric_threshold": float(metric_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "image_pure_area_threshold": float(image_pure_area_threshold),
    }


def load_selected_names(path: Path, limit: int) -> List[str]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    names = list(obj.get("selected_mix_images", [])) + list(obj.get("selected_pure_images", []))
    return names[:limit] if limit > 0 else names


def load_training_file_list_names(path: Path, limit: int) -> List[str]:
    names: List[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = str(row["file_name"]).strip()
            prefix = Path(file_name).name.split("_", 1)[0]
            if prefix:
                names.append(f"{prefix}.png")
            if limit > 0 and len(names) >= limit:
                break
    return names


def load_holdout_eval_config(path: Path) -> Dict[str, object]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return {
        "metric_threshold": float(obj["metric_threshold"]),
        "dbscan_eps": float(obj["dbscan_eps"]),
        "dbscan_min_samples": int(obj["dbscan_min_samples"]),
        "image_pure_area_threshold": float(obj.get("image_pure_area_threshold", 0.6)),
        "win_h": int(obj.get("win_h", 64)),
        "win_w": int(obj.get("win_w", 64)),
        "stride_h": int(obj.get("stride_h", 32)),
        "stride_w": int(obj.get("stride_w", 32)),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize Step1 + Step2 cases using L2-normalized Step1 q-ratio parameters."
    )
    parser.add_argument("--image", type=Path, default=None, help="Single image path to visualize.")
    parser.add_argument("--image_name", type=str, default=None, help="Single image name to locate under pure/mix dirs.")
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--downsample_dir", type=Path, default=DEFAULT_DOWNSAMPLE_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--selected_images_json", type=Path, default=DEFAULT_SELECTED_IMAGES)
    parser.add_argument("--training_file_list_csv", type=Path, default=None)
    parser.add_argument("--predictions_csv", type=Path, default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--holdout_eval_json", type=Path, default=DEFAULT_HOLDOUT_EVAL_JSON)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--step2_json", type=Path, default=DEFAULT_STEP2_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=None)
    parser.add_argument("--win_h", type=int, default=None)
    parser.add_argument("--win_w", type=int, default=None)
    parser.add_argument("--stride_h", type=int, default=None)
    parser.add_argument("--stride_w", type=int, default=None)
    parser.add_argument("--scatter_xlim", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--scatter_ylim", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--limit", type=int, default=20, help="Max number of cases to render in legacy batch modes.")
    parser.add_argument("--sample_seed", type=int, default=20260622)
    parser.add_argument(
        "--preset",
        type=str,
        default="pure200_mix_all",
        help="Named prediction CSV preset. Supported: holdout_mix_plus_pure100, pure200_mix_all",
    )
    parser.add_argument(
        "--source",
        choices=("predictions_csv", "selected_images", "training_file_list"),
        default="predictions_csv",
        help="Batch source when --image/--image_name is not provided.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    holdout_cfg = load_holdout_eval_config(args.holdout_eval_json)
    metric_threshold = float(holdout_cfg["metric_threshold"])
    dbscan_eps = float(holdout_cfg["dbscan_eps"])
    dbscan_min_samples = int(holdout_cfg["dbscan_min_samples"])
    image_pure_area_threshold = (
        float(args.image_pure_area_threshold)
        if args.image_pure_area_threshold is not None
        else float(holdout_cfg["image_pure_area_threshold"])
    )
    win_h = int(args.win_h if args.win_h is not None else holdout_cfg["win_h"])
    win_w = int(args.win_w if args.win_w is not None else holdout_cfg["win_w"])
    stride_h = int(args.stride_h if args.stride_h is not None else holdout_cfg["stride_h"])
    stride_w = int(args.stride_w if args.stride_w is not None else holdout_cfg["stride_w"])

    rank_aligned_jpg_map = build_rank_aligned_jpg_map(
        [p for p in args.downsample_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
        [p for p in args.jpg_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"],
    )

    if args.image is not None:
        image_paths = [args.image]
    elif args.image_name is not None:
        image_paths = [find_image_path(args.image_name, args.pure_dir, args.mix_dir)]
    elif args.source == "predictions_csv":
        names = load_preset_prediction_names(args.predictions_csv, args.preset, sample_seed=args.sample_seed)
        image_paths = [find_image_path(name, args.pure_dir, args.mix_dir) for name in names]
    elif args.source == "training_file_list":
        if args.training_file_list_csv is None:
            raise ValueError("--training_file_list_csv is required when --source=training_file_list")
        names = load_training_file_list_names(args.training_file_list_csv, limit=args.limit)
        image_paths = [find_image_path(name, args.pure_dir, args.mix_dir) for name in names]
    else:
        names = load_selected_names(args.selected_images_json, limit=args.limit)
        image_paths = [find_image_path(name, args.pure_dir, args.mix_dir) for name in names]

    if not image_paths:
        raise RuntimeError("No images selected for visualization.")

    for idx, image_path in enumerate(image_paths, start=1):
        case = evaluate_case_l2norm(
            image_path=image_path,
            jpg_dir=args.jpg_dir,
            rank_aligned_jpg_map=rank_aligned_jpg_map,
            metric_threshold=metric_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            image_pure_area_threshold=image_pure_area_threshold,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        out_path = args.output_dir / str(case["gt_label"]) / f"{image_path.stem}_step1_step2_l2norm_vis.png"
        draw_case_panel(
            case,
            out_path,
            scatter_xlim=(float(args.scatter_xlim[0]), float(args.scatter_xlim[1])),
            scatter_ylim=(float(args.scatter_ylim[0]), float(args.scatter_ylim[1])),
        )
        print(
            f"rendered {idx}/{len(image_paths)} pred={case['pred_label']} gt={case['gt_label']} "
            f"area={float(case['pure_area_ratio']):.4f} step1={int(case['threshold_patch_count'])}/"
            f"{int(case['total_patch_count'])} step2={int(case['clustered_patch_count'])} -> {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
