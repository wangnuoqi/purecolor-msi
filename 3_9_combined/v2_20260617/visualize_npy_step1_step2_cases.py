#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

THIS_DIR = Path(__file__).resolve().parent
_CACHE_ROOT = THIS_DIR / ".runtime-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step1_npy_threshold_search import load_npy_rgb, patch_q_ratio, sliding_positions
from step2_npy_rgbcoord_accuracy_search import (
    dbscan_labels,
    evaluate_cached_image,
    largest_cluster_indices,
    load_metric_threshold,
    pixel_coverage_mask,
)


DEFAULT_NPY_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data_nointer")
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data/JPG")
DEFAULT_HOLDOUT_PREDICTIONS_CSV = THIS_DIR / "w64-32" / "holdout result" / "step1_step2_holdout_predictions.csv"
DEFAULT_THRESHOLD_JSON = THIS_DIR / "w64-32" / "step1result" / "threshold_search.json"
DEFAULT_STEP2_JSON = THIS_DIR / "w64-32" / "step2result" / "step2_rgbcoord_accuracy_search.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "w64-32" / "vis"


def load_step2_params(path: Path) -> tuple[float, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    best = obj["best_result"]
    return float(best["dbscan_eps"]), int(best["dbscan_min_samples"])


def load_prediction_rows(csv_path: Path, only_wrong: bool, limit: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if only_wrong and str(row.get("is_correct", "0")) != "0":
                continue
            rows.append(row)
            if limit > 0 and len(rows) >= limit:
                break
    return rows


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


def jpg_name_from_npy_name(image_name: str) -> str:
    stem = Path(image_name).stem
    prefix = stem.split("_", 1)[0]
    if not prefix:
        raise ValueError(f"Cannot parse JPG prefix from image name: {image_name!r}")
    return f"{prefix}.jpg"


def load_display_image(image_name: str, npy_img: np.ndarray, jpg_dir: Path) -> np.ndarray:
    target_h, target_w = npy_img.shape[:2]
    jpg_path = jpg_dir / jpg_name_from_npy_name(image_name)
    if jpg_path.exists():
        with Image.open(jpg_path) as img:
            rgb = img.convert("RGB")
            resized = rgb.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
            return np.asarray(resized, dtype=np.float32) / 255.0
    return normalize_for_display(npy_img, gamma=2.2)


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
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected HxWx3 image, got shape {img.shape}")
    h, w = img.shape[:2]
    ys = sliding_positions(h, win_h, stride_h)
    xs = sliding_positions(w, win_w, stride_w)
    q_ratios: List[float] = []
    rgb_ratio_points: List[np.ndarray] = []
    patch_bboxes: List[tuple[int, int, int, int]] = []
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
    return np.asarray(q_ratios, dtype=np.float64), np.asarray(rgb_ratio_points, dtype=np.float64), patch_bboxes


def infer_gt_label_from_name(name: str) -> str:
    low = name.lower()
    if "pure" in low:
        return "pure"
    if "mix" in low:
        return "mix"
    return "unknown"


def find_image_path(image_name: str, npy_dir: Path) -> Path:
    path = npy_dir / image_name
    if not path.exists():
        raise FileNotFoundError(f"Missing image: {path}")
    return path


def evaluate_case(
    image_path: Path,
    gt_label: str,
    pred_label_from_csv: str,
    jpg_dir: Path,
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    image_pure_area_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Dict[str, object]:
    img = load_npy_rgb(image_path)
    disp_img = load_display_image(image_path.name, img, jpg_dir)
    q_ratios, rgb_points, patch_bboxes = extract_patch_metrics(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    step1_idx = np.where(q_ratios <= metric_threshold)[0]
    step1_points = rgb_points[step1_idx] if step1_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
    cluster_labels = dbscan_labels(step1_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_local_idx = largest_cluster_indices(cluster_labels)
    step2_idx = step1_idx[largest_local_idx] if largest_local_idx.size > 0 else np.empty((0,), dtype=int)
    step1_mask = pixel_coverage_mask(img.shape[:2], patch_bboxes, step1_idx.tolist())
    step2_mask = pixel_coverage_mask(img.shape[:2], patch_bboxes, step2_idx.tolist())
    pure_area_ratio = float(np.sum(step2_mask)) / float(img.shape[0] * img.shape[1]) if img.size else 0.0
    pred_label = "pure" if pure_area_ratio >= image_pure_area_threshold else "mix"
    return {
        "image_path": str(image_path),
        "image_name": image_path.name,
        "gt_label": gt_label,
        "pred_label": pred_label,
        "pred_label_from_csv": pred_label_from_csv,
        "is_correct": int(pred_label == gt_label),
        "disp_img": disp_img,
        "q_ratios": q_ratios,
        "step1_points": step1_points,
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
    qratio_xlim: tuple[float, float],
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
    ax_hist.set_xlim(float(qratio_xlim[0]), float(qratio_xlim[1]))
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
        f"csv_pred: {case['pred_label_from_csv']}",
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
    ]
    ax_text.text(0.0, 1.0, "\n".join(text_lines), va="top", ha="left", fontsize=10, family="monospace")
    ax_text.set_title("Case Info")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize NPY Step1 + Step2 inference cases.")
    parser.add_argument("--holdout_predictions_csv", type=Path, default=DEFAULT_HOLDOUT_PREDICTIONS_CSV)
    parser.add_argument("--npy_dir", type=Path, default=DEFAULT_NPY_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--step2_json", type=Path, default=DEFAULT_STEP2_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--win_h", type=int, default=64)
    parser.add_argument("--win_w", type=int, default=64)
    parser.add_argument("--stride_h", type=int, default=32)
    parser.add_argument("--stride_w", type=int, default=32)
    parser.add_argument("--scatter_xlim", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--scatter_ylim", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--qratio_xlim", type=float, nargs=2, default=(0.0, 15.0))
    parser.add_argument("--only_wrong", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Named batch preset. Supported: holdout_mix_plus_pure100",
    )
    return parser


def load_preset_prediction_rows(csv_path: Path, preset: str) -> List[Dict[str, str]]:
    if preset != "holdout_mix_plus_pure100":
        raise ValueError(f"Unsupported preset: {preset}")
    rows: List[Dict[str, str]] = []
    mix_rows: List[Dict[str, str]] = []
    pure_rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt_label = str(row.get("gt_label", "")).strip().lower()
            if gt_label == "mix":
                mix_rows.append(row)
            elif gt_label == "pure" and len(pure_rows) < 100:
                pure_rows.append(row)
    rows.extend(mix_rows)
    rows.extend(pure_rows)
    return rows


def main() -> None:
    args = build_arg_parser().parse_args()
    metric_threshold = load_metric_threshold(args.threshold_json)
    dbscan_eps, dbscan_min_samples = load_step2_params(args.step2_json)

    if args.preset is not None:
        prediction_rows = load_preset_prediction_rows(args.holdout_predictions_csv, args.preset)
    else:
        prediction_rows = load_prediction_rows(args.holdout_predictions_csv, only_wrong=args.only_wrong, limit=args.limit)

    if not prediction_rows:
        raise RuntimeError("No rows selected for visualization.")

    for idx, row in enumerate(prediction_rows, start=1):
        image_path = find_image_path(str(row["image_name"]), args.npy_dir)
        case = evaluate_case(
            image_path=image_path,
            gt_label=str(row.get("gt_label", infer_gt_label_from_name(image_path.name))).strip().lower(),
            pred_label_from_csv=str(row.get("pred_label", "")).strip().lower(),
            jpg_dir=args.jpg_dir,
            metric_threshold=metric_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            image_pure_area_threshold=args.image_pure_area_threshold,
            win_h=args.win_h,
            win_w=args.win_w,
            stride_h=args.stride_h,
            stride_w=args.stride_w,
        )
        out_path = args.output_dir / f"{image_path.stem}_step1_step2_vis.png"
        draw_case_panel(
            case,
            out_path,
            scatter_xlim=(float(args.scatter_xlim[0]), float(args.scatter_xlim[1])),
            scatter_ylim=(float(args.scatter_ylim[0]), float(args.scatter_ylim[1])),
            qratio_xlim=(float(args.qratio_xlim[0]), float(args.qratio_xlim[1])),
        )
        print(f"rendered {idx}/{len(prediction_rows)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
