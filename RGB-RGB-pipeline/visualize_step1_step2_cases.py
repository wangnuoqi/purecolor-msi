#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
import random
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
from PIL import Image

from step1_step2_holdout_eval import (
    classify_image_from_pure_area_ratio,
    collect_images,
    dbscan_labels,
    extract_patch_metrics,
    largest_cluster_indices,
    pixel_coverage_mask,
    read_image_lossless,
)


DEFAULT_PURE_DIR = THIS_DIR / "data" / "purecolor_new_blf"
DEFAULT_MIX_DIR = THIS_DIR / "data" / "mixcolor_new_blf"
DEFAULT_DOWNSAMPLE_DIR = THIS_DIR / "data" / "downsample_x8"
DEFAULT_JPG_DIR = THIS_DIR / "data" / "JPG"
DEFAULT_THRESHOLD_JSON = THIS_DIR / "step1 result" / "threshold_search.json"
DEFAULT_STEP2_JSON = THIS_DIR / "step2 result" / "step2_rgbcoord_search.json"
DEFAULT_PREDICTIONS_CSV = Path(
    "/mnt/d/nuoqi/Pure-Color/3_9_combined/v1/RGB-58mix/step1_step2_holdout_predictions.csv"
)
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/3_9_combined/v1/RGB-58mix/vis_step1_step2")


def rgba_overlay(mask: np.ndarray, color=(0.89, 0.10, 0.11), alpha: float = 0.34) -> np.ndarray:
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = 0.0
    overlay[mask, 3] = alpha
    return overlay


def normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    buf = img.astype(np.float32, copy=False)
    min_value = float(buf.min()) if buf.size else 0.0
    max_value = float(buf.max()) if buf.size else 0.0
    value_range = max_value - min_value
    if value_range > 0.0:
        normalized = (buf - min_value) / value_range
    else:
        normalized = np.zeros_like(buf, dtype=np.float32)
    normalized = np.clip(normalized, 0.0, 1.0)
    gamma_exponent = 1.0 / gamma if gamma > 0 else 1.0
    return np.power(normalized, gamma_exponent)


def jpg_name_from_png_name(image_name: str) -> str:
    return f"{Path(image_name).stem}.jpg"


def build_rank_aligned_jpg_map(downsample_png_paths: List[Path], jpg_paths: List[Path]) -> Dict[str, Path]:
    png_sorted = sorted(downsample_png_paths, key=lambda p: p.name)
    jpg_sorted = sorted(jpg_paths, key=lambda p: p.name)
    count = min(len(png_sorted), len(jpg_sorted))
    return {png_sorted[i].name: jpg_sorted[i] for i in range(count)}


def load_display_image_from_jpg(
    image_name: str,
    jpg_dir: Path,
    target_hw: tuple[int, int],
    rank_aligned_jpg_map: Dict[str, Path] | None = None,
) -> np.ndarray | None:
    jpg_path = jpg_dir / jpg_name_from_png_name(image_name)
    if not jpg_path.exists():
        if rank_aligned_jpg_map is None:
            return None
        jpg_path = rank_aligned_jpg_map.get(image_name)
        if jpg_path is None or not jpg_path.exists():
            return None
    target_h, target_w = target_hw
    with Image.open(jpg_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def load_metric_threshold(path: Path) -> float:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return float(obj["best_threshold"]["threshold"])


def load_step2_params(path: Path) -> tuple[float, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    best = obj["best_result"]
    return float(best["dbscan_eps"]), int(best["dbscan_min_samples"])


def resolve_visualization_params(
    threshold_json: Path,
    step2_json: Path,
    metric_threshold_override: float | None,
    dbscan_eps_override: float | None,
    dbscan_min_samples_override: int | None,
) -> tuple[float, float, int]:
    metric_threshold = (
        float(metric_threshold_override)
        if metric_threshold_override is not None
        else load_metric_threshold(threshold_json)
    )
    json_dbscan_eps, json_dbscan_min_samples = load_step2_params(step2_json)
    dbscan_eps = float(dbscan_eps_override) if dbscan_eps_override is not None else json_dbscan_eps
    dbscan_min_samples = (
        int(dbscan_min_samples_override)
        if dbscan_min_samples_override is not None
        else json_dbscan_min_samples
    )
    return metric_threshold, dbscan_eps, dbscan_min_samples


def infer_gt_label_from_path(path: Path) -> str:
    name = path.name.lower()
    parent = path.parent.name.lower()
    if "pure" in name or "pure" in parent:
        return "pure"
    if "mix" in name or "mix" in parent:
        return "mix"
    return "unknown"


def find_image_path(image_name: str, pure_dir: Path, mix_dir: Path) -> Path:
    for root in [pure_dir, mix_dir]:
        candidate = root / image_name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not locate image {image_name} under {pure_dir} or {mix_dir}")


def evaluate_case(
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
    q_ratios, rgb_points, patch_bboxes = extract_patch_metrics(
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


def draw_case_panel(
    case: Dict[str, object],
    out_path: Path,
    scatter_xlim: tuple[float, float],
    scatter_ylim: tuple[float, float],
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.5), dpi=180)
    disp_img = np.asarray(case["disp_img"], dtype=np.float32)

    axes[0, 0].imshow(disp_img)
    axes[0, 0].set_title("Original")
    axes[0, 0].set_axis_off()

    axes[0, 1].imshow(disp_img)
    axes[0, 1].imshow(rgba_overlay(np.asarray(case["step1_mask"], dtype=bool), color=(0.10, 0.45, 0.85), alpha=0.32))
    axes[0, 1].set_title("Step1 Pure-Patch Overlay")
    axes[0, 1].set_axis_off()

    axes[0, 2].imshow(disp_img)
    axes[0, 2].imshow(rgba_overlay(np.asarray(case["step2_mask"], dtype=bool), color=(0.85, 0.15, 0.10), alpha=0.34))
    axes[0, 2].set_title("Step2 Largest-Cluster Overlay")
    axes[0, 2].set_axis_off()

    ax_scatter = axes[1, 0]
    step1_points = np.asarray(case["step1_points"], dtype=np.float64)
    step2_points = np.asarray(case["step2_points"], dtype=np.float64)
    if step1_points.size > 0:
        ax_scatter.scatter(step1_points[:, 0], step1_points[:, 1], s=20, c="#457b9d", linewidths=0.0, alpha=0.85, label="step1 threshold patches")
    if step2_points.size > 0:
        ax_scatter.scatter(step2_points[:, 0], step2_points[:, 1], s=28, c="#c1121f", linewidths=0.0, alpha=0.95, label="step2 largest cluster")
    ax_scatter.set_xlabel("mean R / (R + G + B)")
    ax_scatter.set_ylabel("mean G / (R + G + B)")
    ax_scatter.set_title("RGB Coord Scatter")
    ax_scatter.set_xlim(float(scatter_xlim[0]), float(scatter_xlim[1]))
    ax_scatter.set_ylim(float(scatter_ylim[0]), float(scatter_ylim[1]))
    ax_scatter.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
    ax_scatter.legend(loc="best", fontsize=8)

    ax_hist = axes[1, 1]
    q_ratios = np.asarray(case["q_ratios"], dtype=np.float64)
    if q_ratios.size > 0:
        ax_hist.hist(q_ratios, bins=40, color="#9ecae1", edgecolor="white", linewidth=0.5)
    ax_hist.axvline(float(case["metric_threshold"]), color="#1f1f1f", linestyle="--", linewidth=1.5)
    ax_hist.set_title("Patch q-ratio Histogram")
    ax_hist.set_xlabel("q-ratio")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.35)

    ax_text = axes[1, 2]
    ax_text.axis("off")
    text_lines = [
        f"image: {case['image_name']}",
        f"gt: {case['gt_label']}",
        f"pred: {case['pred_label']}",
        "",
        "[step1]",
        f"metric_threshold: {float(case['metric_threshold']):.4f}",
        f"threshold_patch_count: {int(case['threshold_patch_count'])}",
        f"total_patch_count: {int(case['total_patch_count'])}",
        "",
        "[step2]",
        f"dbscan_eps: {float(case['dbscan_eps']):.4f}",
        f"dbscan_min_samples: {int(case['dbscan_min_samples'])}",
        f"clustered_patch_count: {int(case['clustered_patch_count'])}",
        f"pure_area_ratio: {float(case['pure_area_ratio']):.4f}",
        f"image_pure_area_threshold: {float(case['image_pure_area_threshold']):.4f}",
        f"pure if ratio >= threshold: {float(case['pure_area_ratio']) >= float(case['image_pure_area_threshold'])}",
    ]
    ax_text.text(0.0, 1.0, "\n".join(text_lines), va="top", ha="left", fontsize=10, family="monospace")
    ax_text.set_title("Case Info")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def load_prediction_names(csv_path: Path, only_wrong: bool, limit: int) -> List[str]:
    names: List[str] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if only_wrong and str(row.get("is_correct", "0")) != "0":
                continue
            names.append(str(row["image_name"]))
            if limit > 0 and len(names) >= limit:
                break
    return names


def load_preset_prediction_names(csv_path: Path, preset: str, sample_seed: int) -> List[str]:
    if preset not in {"holdout_mix_plus_pure100", "pure200_mix_all"}:
        raise ValueError(f"Unsupported preset: {preset}")

    mix_names: List[str] = []
    pure_names: List[str] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt_label = str(row.get("gt_label", "")).strip().lower()
            image_name = str(row.get("image_name", "")).strip()
            if not image_name:
                continue
            if gt_label == "mix":
                mix_names.append(image_name)
            elif gt_label == "pure":
                pure_names.append(image_name)
    if preset == "pure200_mix_all":
        sampled_pure_names = list(pure_names)
        rng = random.Random(sample_seed)
        rng.shuffle(sampled_pure_names)
        sampled_pure_names = sampled_pure_names[: min(200, len(sampled_pure_names))]
        return sorted(sampled_pure_names) + mix_names

    pure_names = pure_names[:100]
    return mix_names + pure_names


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize the RGB-pipeline Step1 + Step2 inference on selected images."
    )
    parser.add_argument("--image", type=Path, default=None, help="Single image path to visualize.")
    parser.add_argument("--image_name", type=str, default=None, help="Single image name to locate under pure/mix dirs.")
    parser.add_argument("--predictions_csv", type=Path, default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--downsample_dir", type=Path, default=DEFAULT_DOWNSAMPLE_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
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
    parser.add_argument("--sample_seed", type=int, default=20260622)
    parser.add_argument("--scatter_xlim", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--scatter_ylim", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--only_wrong", action="store_true", help="When using predictions_csv, only render wrong cases.")
    parser.add_argument("--limit", type=int, default=20, help="Max number of cases to render in batch mode.")
    parser.add_argument(
        "--preset",
        type=str,
        default="pure200_mix_all",
        help="Named batch preset. Supported: holdout_mix_plus_pure100, pure200_mix_all",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    metric_threshold, dbscan_eps, dbscan_min_samples = resolve_visualization_params(
        threshold_json=args.threshold_json,
        step2_json=args.step2_json,
        metric_threshold_override=args.metric_threshold_override,
        dbscan_eps_override=args.dbscan_eps_override,
        dbscan_min_samples_override=args.dbscan_min_samples_override,
    )
    rank_aligned_jpg_map = build_rank_aligned_jpg_map(
        [p for p in args.downsample_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
        [p for p in args.jpg_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"],
    )

    image_paths: List[Path] = []
    if args.image is not None:
        image_paths = [args.image]
    elif args.image_name is not None:
        image_paths = [find_image_path(args.image_name, args.pure_dir, args.mix_dir)]
    else:
        if args.preset is not None:
            names = load_preset_prediction_names(args.predictions_csv, args.preset, sample_seed=args.sample_seed)
        else:
            names = load_prediction_names(args.predictions_csv, only_wrong=args.only_wrong, limit=args.limit)
        image_paths = [find_image_path(name, args.pure_dir, args.mix_dir) for name in names]

    if not image_paths:
        raise RuntimeError("No images selected for visualization.")

    for idx, image_path in enumerate(image_paths, start=1):
        case = evaluate_case(
            image_path=image_path,
            jpg_dir=args.jpg_dir,
            rank_aligned_jpg_map=rank_aligned_jpg_map,
            metric_threshold=metric_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            image_pure_area_threshold=args.image_pure_area_threshold,
            win_h=args.win_h,
            win_w=args.win_w,
            stride_h=args.stride_h,
            stride_w=args.stride_w,
        )
        out_path = args.output_dir / str(case["gt_label"]) / f"{image_path.stem}_step1_step2_vis.png"
        draw_case_panel(
            case,
            out_path,
            scatter_xlim=(float(args.scatter_xlim[0]), float(args.scatter_xlim[1])),
            scatter_ylim=(float(args.scatter_ylim[0]), float(args.scatter_ylim[1])),
        )
        print(f"rendered {idx}/{len(image_paths)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
