#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from feat_extract_v4_sw import (
    IMG_SUFFIXES,
    _collect_images,
    _global_mid_brightness_mask,
    _read_image_lossless,
    extract_patch_features_sliding,
)


def _normalize_label(raw: str) -> Optional[str]:
    txt = str(raw).strip().lower()
    if txt.startswith("pure"):
        return "pure"
    if txt.startswith("mix"):
        return "mix"
    if txt == "0":
        return "pure"
    if txt == "1":
        return "mix"
    return None


def _infer_label_from_path(path: Path) -> Optional[str]:
    low_parts = [part.lower() for part in path.parts]
    for part in reversed(low_parts[-4:]):
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", part) if tok]
        if any(tok == "pure" or tok.startswith("pure") for tok in tokens):
            return "pure"
        if any(tok == "mix" or tok.startswith("mix") for tok in tokens):
            return "mix"

    stem = path.stem.lower()
    if stem.startswith("pure_"):
        return "pure"
    if stem.startswith("mix_"):
        return "mix"
    return None


def _load_label_map(labels_csv: Optional[Path], image_paths: Sequence[Path]) -> Dict[str, str]:
    label_map: Dict[str, str] = {}
    name_set = {p.name for p in image_paths}

    if labels_csv is not None and labels_csv.exists():
        with labels_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fn = str(row.get("filename", "")).strip()
                if not fn or fn not in name_set:
                    continue
                cls_name = _normalize_label(row.get("class_name", ""))
                if cls_name is None:
                    cls_name = _normalize_label(row.get("label", ""))
                if cls_name is not None:
                    label_map[fn] = cls_name

    for path in image_paths:
        if path.name in label_map:
            continue
        inferred = _infer_label_from_path(path)
        if inferred is not None:
            label_map[path.name] = inferred

    return label_map


def _normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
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


def _draw_scatter_on_ax(ax, points: np.ndarray, title: str, color: str) -> None:
    if points.size > 0:
        ax.scatter(points[:, 0], points[:, 1], s=16, c=color, linewidths=0.0, alpha=0.90)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("r = R / (R + G + B)")
    ax.set_ylabel("g = G / (R + G + B)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)


def _intersection_patch_indices(
    mean_points: np.ndarray,
    median_points: np.ndarray,
    intersection_tol: float,
) -> np.ndarray:
    if mean_points.shape != median_points.shape:
        raise ValueError("mean_points and median_points must share the same shape")
    if mean_points.ndim != 2 or mean_points.shape[1] != 2:
        raise ValueError("points must be shaped as [N, 2]")
    if mean_points.size == 0:
        return np.empty((0,), dtype=int)

    diff = np.abs(mean_points - median_points)
    keep = np.all(diff <= intersection_tol, axis=1)
    return np.where(keep)[0]


def _patch_keep_flags(
    mean_points: np.ndarray,
    median_points: np.ndarray,
    intersection_tol: float,
) -> np.ndarray:
    if mean_points.shape != median_points.shape:
        raise ValueError("mean_points and median_points must share the same shape")
    if mean_points.ndim != 2 or mean_points.shape[1] != 2:
        raise ValueError("points must be shaped as [N, 2]")
    if mean_points.size == 0:
        return np.empty((0,), dtype=bool)

    diff = np.abs(mean_points - median_points)
    return np.all(diff <= intersection_tol, axis=1)


def _bbox_intersection(
    bbox_a: Sequence[int],
    bbox_b: Sequence[int],
) -> Optional[tuple[int, int, int, int]]:
    ax0, ay0, ax1, ay1 = [int(v) for v in bbox_a]
    bx0, by0, bx1, by1 = [int(v) for v in bbox_b]
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _conflicting_overlap_regions(
    patch_feats: Sequence,
    keep_flags: np.ndarray,
    mean_points: np.ndarray,
    median_points: np.ndarray,
) -> tuple[List[tuple[int, int, int, int]], np.ndarray, List[List[int]]]:
    if len(patch_feats) != int(keep_flags.size):
        raise ValueError("patch_feats and keep_flags must have the same length")

    overlap_boxes: List[tuple[int, int, int, int]] = []
    conflict_patch_ids = set()
    conflict_pairs: List[List[int]] = []

    for i, feat_i in enumerate(patch_feats):
        for j in range(i + 1, len(patch_feats)):
            if bool(keep_flags[i]) == bool(keep_flags[j]):
                continue

            feat_j = patch_feats[j]
            overlap = _bbox_intersection(feat_i.bbox, feat_j.bbox)
            if overlap is None:
                continue

            overlap_boxes.append(overlap)
            conflict_patch_ids.add(int(feat_i.patch_id))
            conflict_patch_ids.add(int(feat_j.patch_id))
            conflict_pairs.append([int(feat_i.patch_id), int(feat_j.patch_id)])

    if not conflict_patch_ids:
        return overlap_boxes, np.empty((0, 2), dtype=np.float64), conflict_pairs

    conflict_idx = np.asarray(sorted(conflict_patch_ids), dtype=int)
    conflict_points = 0.5 * (mean_points[conflict_idx] + median_points[conflict_idx])
    return overlap_boxes, conflict_points, conflict_pairs


def _draw_intersection_scatter_on_ax(ax, intersection_points: np.ndarray, title: str) -> None:
    if intersection_points.size > 0:
        ax.scatter(
            intersection_points[:, 0],
            intersection_points[:, 1],
            s=28,
            c="#2a9d8f",
            marker="o",
            linewidths=0.0,
            alpha=0.95,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("r = R / (R + G + B)")
    ax.set_ylabel("g = G / (R + G + B)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)


def _draw_patch_overlay_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence,
    overlap_boxes: Sequence[Sequence[int]],
    title: str,
) -> None:
    h, w = img.shape[:2]
    ax.imshow(img)

    y_edges = sorted({0, h} | {int(feat.bbox[1]) for feat in patch_feats} | {int(feat.bbox[3]) for feat in patch_feats})
    x_edges = sorted({0, w} | {int(feat.bbox[0]) for feat in patch_feats} | {int(feat.bbox[2]) for feat in patch_feats})

    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    selected_mask = np.zeros((h, w), dtype=bool)
    for bbox in overlap_boxes:
        if len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [int(v) for v in bbox]
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        selected_mask[y0:y1, x0:x1] = True

    if selected_mask.any():
        overlay_red = np.zeros((h, w, 4), dtype=np.float32)
        overlay_red[selected_mask, 0] = 1.0
        overlay_red[selected_mask, 3] = 0.28
        ax.imshow(overlay_red)

    ax.set_title(title)
    ax.set_axis_off()


def _save_four_in_one_figure(
    disp_img: np.ndarray,
    patch_feats: Sequence,
    mean_points: np.ndarray,
    median_points: np.ndarray,
    conflict_points: np.ndarray,
    overlap_boxes: Sequence[Sequence[int]],
    out_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), dpi=180)

    _draw_scatter_on_ax(axes[0, 0], mean_points, "mean rg", "#c1121f")
    _draw_scatter_on_ax(axes[0, 1], median_points, "median rg", "#1d3557")
    _draw_intersection_scatter_on_ax(axes[1, 0], conflict_points, "conflict patch centers")
    _draw_patch_overlay_on_ax(
        axes[1, 1],
        img=disp_img,
        patch_feats=patch_feats,
        overlap_boxes=overlap_boxes,
        title="conflicting overlap regions",
    )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _process_single_image(
    image_path: Path,
    gt_label: str,
    source_name: str,
    output_root: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    intersection_tol: float,
) -> Dict[str, object]:
    img = _read_image_lossless(image_path)
    disp_img = _normalize_for_display(img, gamma=2.2)
    _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    patch_feats = extract_patch_features_sliding(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )

    mean_points = np.asarray([feat.mean_rg for feat in patch_feats], dtype=np.float64)
    median_points = np.asarray([feat.median_rg for feat in patch_feats], dtype=np.float64)
    keep_flags = _patch_keep_flags(
        mean_points=mean_points,
        median_points=median_points,
        intersection_tol=intersection_tol,
    )
    intersection_idx = np.where(keep_flags)[0]
    overlap_boxes, conflict_points, conflict_pairs = _conflicting_overlap_regions(
        patch_feats=patch_feats,
        keep_flags=keep_flags,
        mean_points=mean_points,
        median_points=median_points,
    )

    case_output_dir = output_root / source_name
    base_name = image_path.stem
    name_suffix = "-blf" if "blf" in source_name.lower() else ""
    title_prefix = (
        f"{source_name} | {base_name} | label={gt_label} | "
        f"keep={int(intersection_idx.size)} | conflict_overlap={len(overlap_boxes)} | "
        f"win={win_h}x{win_w} | "
        f"stride={stride_h}x{stride_w} | tol={intersection_tol:.4f}"
    )
    combo_path = case_output_dir / f"{base_name}{name_suffix}.png"

    _save_four_in_one_figure(
        disp_img=disp_img,
        patch_feats=patch_feats,
        mean_points=mean_points,
        median_points=median_points,
        conflict_points=conflict_points,
        overlap_boxes=overlap_boxes,
        out_path=combo_path,
        title=title_prefix,
    )

    return {
        "source_name": source_name,
        "image_name": image_path.name,
        "image_path": str(image_path),
        "label": gt_label,
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "min_valid_ratio": float(min_valid_ratio),
        "min_valid_pixels": int(min_valid_pixels),
        "intersection_tol": float(intersection_tol),
        "total_patch_count": int(len(patch_feats)),
        "keep_count": int(intersection_idx.size),
        "keep_patch_ids": intersection_idx.tolist(),
        "conflict_overlap_count": int(len(overlap_boxes)),
        "conflict_overlap_boxes": [list(box) for box in overlap_boxes],
        "conflict_patch_pairs": conflict_pairs,
        "combo_plot": str(combo_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize v4 sliding-window rg features for test_input and testinput-blf. "
            "Each image exports a 4-in-1 figure with mean rg, median rg, "
            "conflict scatter, and the conflicting-overlap overlay."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test_input"),
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
        ],
        help="One or more image directories.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v4/slide-window/w-8/feat-comp"),
        help="Root directory for exported figures and summaries.",
    )
    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)
    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument(
        "--intersection_tol",
        type=float,
        default=0.005,
        help="Treat a patch as keep when abs(mean_rg - median_rg) <= tol on both axes.",
    )
    parser.add_argument("--max_images", type=int, default=0, help="Use first N images from each input dir.")
    parser.add_argument("--random_sample", type=int, default=0, help="Randomly sample N images from each input dir.")
    parser.add_argument("--sample_seed", type=int, default=20260416)
    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if args.intersection_tol < 0.0:
        raise ValueError("--intersection_tol must be >= 0")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")

    rows: List[Dict[str, object]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_path in args.input:
        image_paths = _collect_images(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
        )
        image_paths = [p for p in image_paths if p.suffix.lower() in IMG_SUFFIXES]
        if not image_paths:
            raise RuntimeError(f"No images found under {input_path}")

        source_name = input_path.stem if input_path.is_dir() else input_path.parent.stem
        labels_csv = input_path / "labels.csv" if input_path.is_dir() else input_path.parent / "labels.csv"
        label_map = _load_label_map(labels_csv if labels_csv.exists() else None, image_paths)

        missing_labels = [p.name for p in image_paths if p.name not in label_map]
        if missing_labels:
            raise RuntimeError(
                f"Missing labels for {len(missing_labels)} images under {input_path}. "
                f"Examples: {missing_labels[:10]}"
            )

        for idx, image_path in enumerate(image_paths, start=1):
            row = _process_single_image(
                image_path=image_path,
                gt_label=label_map[image_path.name],
                source_name=source_name,
                output_root=args.output_dir,
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                brightness_low_percentile=args.brightness_low_percentile,
                brightness_high_percentile=args.brightness_high_percentile,
                min_valid_ratio=args.min_valid_ratio,
                min_valid_pixels=args.min_valid_pixels,
                intersection_tol=args.intersection_tol,
            )
            rows.append(row)

            if idx % 50 == 0 or idx == len(image_paths):
                print(f"processed {idx}/{len(image_paths)} from {source_name}")

    summary_json = args.output_dir / "summary.json"
    summary_csv = args.output_dir / "summary.csv"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "source_name",
        "image_name",
        "image_path",
        "label",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "min_valid_ratio",
        "min_valid_pixels",
        "intersection_tol",
        "total_patch_count",
        "intersection_count",
        "combo_plot",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in csv_keys})

    print(f"[Done] exported {len(rows)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
