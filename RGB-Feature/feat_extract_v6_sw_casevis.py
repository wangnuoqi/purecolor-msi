#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from feat_extract_v6_sw_v2 import (
    _collect_images,
    _dbscan_labels,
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


def _global_mid_brightness_mask(
    img: np.ndarray,
    low_percentile: float,
    high_percentile: float,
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


def _patch_rg_median(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> np.ndarray:
    pixels = patch.reshape(-1, 3).astype(np.float64)
    mask_flat = patch_mask.reshape(-1)

    valid_count = int(mask_flat.sum())
    total_count = int(mask_flat.size)
    min_need = max(min_valid_pixels, int(total_count * min_valid_ratio))

    if valid_count >= min_need:
        pixels = pixels[mask_flat]

    rg = _rg_from_pixels(pixels)
    if rg.shape[0] == 0:
        return np.array([0.0, 0.0], dtype=np.float64)
    return np.median(rg, axis=0)


def _connected_components_from_adjacency(adj: np.ndarray) -> List[np.ndarray]:
    n = adj.shape[0]
    if n == 0:
        return []

    visited = np.zeros(n, dtype=bool)
    components: List[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.where(adj[u])[0]
            for v in nbrs.tolist():
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        components.append(np.asarray(comp, dtype=int))
    return components


def _refine_dbscan_labels_by_chain_filter(
    points: np.ndarray,
    dbscan_labels: np.ndarray,
    chain_eps: float,
    refined_min_cluster_size: int,
) -> Tuple[np.ndarray, int]:
    n = points.shape[0]
    out = np.full(n, -1, dtype=int)
    next_label = 0

    cluster_ids = np.unique(dbscan_labels[dbscan_labels >= 0])
    for cid in cluster_ids.tolist():
        idx = np.where(dbscan_labels == cid)[0]
        if idx.size == 0:
            continue

        pts = points[idx]
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        adjacency = dmat <= chain_eps
        components = _connected_components_from_adjacency(adjacency)

        for comp_local in components:
            comp_idx = idx[comp_local]
            if comp_idx.size < refined_min_cluster_size:
                continue
            out[comp_idx] = next_label
            next_label += 1

    return out, int(next_label)


def _largest_cluster_indices(labels: np.ndarray) -> np.ndarray:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0,), dtype=int)

    unique, counts = np.unique(valid, return_counts=True)
    largest_label = int(unique[int(np.argmax(counts))])
    return np.where(labels == largest_label)[0]


def _largest_connected_component_patch_ids(
    selected_patch_ids: Sequence[int],
    patch_feats: Sequence,
) -> Tuple[List[int], int]:
    if not selected_patch_ids:
        return [], 0

    patch_by_id = {int(feat.patch_id): feat for feat in patch_feats}
    selected_set = {int(pid) for pid in selected_patch_ids if int(pid) in patch_by_id}
    if not selected_set:
        return [], 0

    coord_to_pid = {
        (int(feat.grid_row), int(feat.grid_col)): int(feat.patch_id)
        for feat in patch_feats
        if int(feat.patch_id) in selected_set
    }
    visited = set()
    best_area = 0
    best_component: List[int] = []

    for pid in selected_patch_ids:
        pid = int(pid)
        if pid not in selected_set or pid in visited:
            continue

        feat = patch_by_id[pid]
        stack = [(int(feat.grid_row), int(feat.grid_col))]
        visited.add(pid)
        component: List[int] = []
        area = 0

        while stack:
            cy, cx = stack.pop()
            cur_pid = coord_to_pid.get((cy, cx))
            if cur_pid is None:
                continue

            component.append(cur_pid)
            area += int(patch_by_id[cur_pid].area)

            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                nbr_pid = coord_to_pid.get((ny, nx))
                if nbr_pid is None or nbr_pid in visited:
                    continue
                visited.add(nbr_pid)
                stack.append((ny, nx))

        if area > best_area:
            best_area = area
            best_component = component

    return sorted(best_component), best_area


def _union_cover_mask(
    patch_feats: Sequence,
    selected_patch_ids: Sequence[int],
    valid_mask: np.ndarray,
) -> np.ndarray:
    h, w = valid_mask.shape
    cover = np.zeros((h, w), dtype=bool)
    for pid in selected_patch_ids:
        pid = int(pid)
        if pid < 0 or pid >= len(patch_feats):
            continue
        x0, y0, x1, y1 = patch_feats[pid].bbox
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        cover[y0:y1, x0:x1] = True
    return cover & valid_mask


def _normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    buf = img.astype(np.float32)
    min_value = float(buf.min()) if buf.size else 0.0
    max_value = float(buf.max()) if buf.size else 0.0
    value_range = max_value - min_value
    gamma_exponent = 1.0 / gamma if gamma > 0 else 1.0

    if value_range > 0.0:
        normalized = (buf - min_value) / value_range
    else:
        normalized = np.zeros_like(buf, dtype=np.float32)

    normalized = np.clip(normalized, 0.0, 1.0)
    gamma_adjusted = np.power(normalized, gamma_exponent)
    return gamma_adjusted


def _label_to_color(labels: np.ndarray, cmap_name: str = "tab20") -> np.ndarray:
    import matplotlib.pyplot as plt

    if labels.size == 0:
        return np.zeros((0, 4), dtype=np.float64)

    cmap = plt.get_cmap(cmap_name)
    colors = np.zeros((labels.size, 4), dtype=np.float64)
    unique = np.unique(labels[labels >= 0])
    for idx, label in enumerate(unique.tolist()):
        colors[labels == label] = cmap(idx % cmap.N)
    colors[labels < 0] = (0.62, 0.62, 0.62, 0.70)
    return colors


def _draw_grid_overlay_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence,
    brightness_mask: np.ndarray,
    union_valid_mask: np.ndarray,
    overlay_title: str,
) -> None:
    h, w = img.shape[:2]
    ax.imshow(img)

    y_edges = sorted(
        {0, h} | {int(feat.bbox[1]) for feat in patch_feats} | {int(feat.bbox[3]) for feat in patch_feats}
    )
    x_edges = sorted(
        {0, w} | {int(feat.bbox[0]) for feat in patch_feats} | {int(feat.bbox[2]) for feat in patch_feats}
    )

    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    if brightness_mask.shape[:2] == img.shape[:2]:
        overlay_black = np.zeros((h, w, 4), dtype=np.float32)
        masked = ~brightness_mask
        overlay_black[masked, 3] = 0.45
        ax.imshow(overlay_black)

    if union_valid_mask.shape[:2] == img.shape[:2] and union_valid_mask.any():
        overlay_red = np.zeros((h, w, 4), dtype=np.float32)
        overlay_red[union_valid_mask, 0] = 1.0
        overlay_red[union_valid_mask, 3] = 0.28
        ax.imshow(overlay_red)

    ax.set_title(overlay_title)
    ax.set_axis_off()


def _plot_overlay_with_scatter(
    disp_img: np.ndarray,
    patch_feats: Sequence,
    brightness_mask: np.ndarray,
    union_valid_mask: np.ndarray,
    mean_points: np.ndarray,
    median_points: np.ndarray,
    labels_mean: np.ndarray,
    labels_median: np.ndarray,
    union_idx: Sequence[int],
    out_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 7.6), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.25, 1.25])
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_grid = fig.add_subplot(gs[0, 1])
    ax_mean = fig.add_subplot(gs[1, 0])
    ax_median = fig.add_subplot(gs[1, 1])

    ax_raw.imshow(disp_img)
    ax_raw.set_title("raw (min-max, gamma=2.2)")
    ax_raw.set_axis_off()

    _draw_grid_overlay_on_ax(
        ax=ax_grid,
        img=disp_img,
        patch_feats=patch_feats,
        brightness_mask=brightness_mask,
        union_valid_mask=union_valid_mask,
        overlay_title="sliding windows + union-valid pixels",
    )

    colors_mean = _label_to_color(labels_mean)
    colors_median = _label_to_color(labels_median)

    ax_mean.scatter(mean_points[:, 0], mean_points[:, 1], s=12, c=colors_mean, linewidths=0.0)
    ax_median.scatter(median_points[:, 0], median_points[:, 1], s=12, c=colors_median, linewidths=0.0)

    if union_idx:
        union_idx_arr = np.asarray(union_idx, dtype=int)
        ax_mean.scatter(
            mean_points[union_idx_arr, 0],
            mean_points[union_idx_arr, 1],
            s=28,
            facecolors="none",
            edgecolors="#000000",
            linewidths=0.7,
        )
        ax_median.scatter(
            median_points[union_idx_arr, 0],
            median_points[union_idx_arr, 1],
            s=28,
            facecolors="none",
            edgecolors="#000000",
            linewidths=0.7,
        )

    for ax, subtitle in ((ax_mean, "mean rg"), (ax_median, "median rg")):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("r = R / (R + G + B)")
        ax.set_ylabel("g = G / (R + G + B)")
        ax.set_title(subtitle)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _case_subdir(gt: str, pred: str) -> str:
    if gt == pred and gt == "pure":
        return "successcase_gt_pure_pred_pure"
    if gt == pred and gt == "mix":
        return "successcase_gt_mix_pred_mix"
    if gt == "mix" and pred == "pure":
        return "failurecase_gt_mix_pred_pure"
    if gt == "pure" and pred == "mix":
        return "failurecase_gt_pure_pred_mix"
    return "unknown_case"


def _compute_confusion(rows: Sequence[Dict]) -> Dict[str, object]:
    confusion = {
        "gt_pure_pred_pure": 0,
        "gt_pure_pred_mix": 0,
        "gt_mix_pred_pure": 0,
        "gt_mix_pred_mix": 0,
    }

    for row in rows:
        gt = str(row["gt_label"])
        pred = str(row["prediction"])
        key = f"gt_{gt}_pred_{pred}"
        if key in confusion:
            confusion[key] += 1

    total = len(rows)
    correct = confusion["gt_pure_pred_pure"] + confusion["gt_mix_pred_mix"]
    accuracy = float(correct / total) if total > 0 else 0.0

    return {
        "total": int(total),
        "correct": int(correct),
        "accuracy": float(accuracy),
        "confusion_matrix": confusion,
    }


def run_single_image_visualization(
    image_path: Path,
    output_dir: Path,
    gt_label: str,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
    chain_eps: float,
    refined_min_cluster_size: int,
    decision_threshold: float,
) -> Dict:
    img = _read_image_lossless(image_path)
    disp_img = _normalize_for_display(img, gamma=2.2)
    brightness_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    patch_feats, _ = extract_patch_features_sliding(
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
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)

    median_points = []
    for pf in patch_feats:
        x0, y0, x1, y1 = pf.bbox
        patch = img[y0:y1, x0:x1, :3]
        patch_mask = brightness_mask[y0:y1, x0:x1]
        median_points.append(
            _patch_rg_median(
                patch=patch,
                patch_mask=patch_mask,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
        )
    median_points = np.asarray(median_points, dtype=np.float64)

    labels_mean_raw = _dbscan_labels(mean_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    labels_median_raw = _dbscan_labels(median_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    labels_mean, _ = _refine_dbscan_labels_by_chain_filter(
        points=mean_points,
        dbscan_labels=labels_mean_raw,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
    )
    labels_median, _ = _refine_dbscan_labels_by_chain_filter(
        points=median_points,
        dbscan_labels=labels_median_raw,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
    )

    idx_mean = _largest_cluster_indices(labels_mean)
    idx_median = _largest_cluster_indices(labels_median)
    union_patch_ids = sorted(set(idx_mean.tolist()) & set(idx_median.tolist()))
    largest_cc_patch_ids, _ = _largest_connected_component_patch_ids(
        selected_patch_ids=union_patch_ids,
        patch_feats=patch_feats,
    )

    union_valid_mask = _union_cover_mask(
        patch_feats=patch_feats,
        selected_patch_ids=union_patch_ids,
        valid_mask=brightness_mask,
    )
    largest_cc_mask = _union_cover_mask(
        patch_feats=patch_feats,
        selected_patch_ids=largest_cc_patch_ids,
        valid_mask=brightness_mask,
    )
    valid_pixel_count = int(brightness_mask.sum())
    union_area_ratio = float(union_valid_mask.sum() / max(valid_pixel_count, 1))
    largest_cc_area_ratio = float(largest_cc_mask.sum() / max(valid_pixel_count, 1))
    pred_ratio = union_area_ratio
    pred = "pure" if pred_ratio >= decision_threshold else "mix"
    case_dir = output_dir / _case_subdir(gt_label, pred)
    combo_path = case_dir / f"{image_path.stem}_combo.png"

    title = (
        f"gt={gt_label}, pred={pred}, ratio={pred_ratio:.4f}, "
        f"cc={largest_cc_area_ratio:.4f}, win={win_h}x{win_w}, stride={stride_h}x{stride_w}"
    )
    _plot_overlay_with_scatter(
        disp_img=disp_img,
        patch_feats=patch_feats,
        brightness_mask=brightness_mask,
        union_valid_mask=union_valid_mask,
        mean_points=mean_points,
        median_points=median_points,
        labels_mean=labels_mean,
        labels_median=labels_median,
        union_idx=union_patch_ids,
        out_path=combo_path,
        title=title,
    )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "gt_label": gt_label,
        "prediction": pred,
        "is_success": bool(gt_label == pred),
        "case_dir": str(case_dir),
        "visualization_path": str(combo_path),
        "decision_threshold": float(decision_threshold),
        "largest_union_cluster_area_ratio": pred_ratio,
        "largest_union_cluster_area_ratio_recomputed": largest_cc_area_ratio,
        "union_area_ratio": pred_ratio,
        "union_count": int(len(union_patch_ids)),
        "largest_connected_cluster_patch_count": int(len(largest_cc_patch_ids)),
        "largest_connected_cluster_patch_ids": largest_cc_patch_ids,
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "min_valid_ratio": float(min_valid_ratio),
        "min_valid_pixels": int(min_valid_pixels),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "chain_eps": float(chain_eps),
        "refined_min_cluster_size": int(refined_min_cluster_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate v6 sliding-window failure cases with v4-style visualization/output, "
            "using DBSCAN followed by chain filtering."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input image directory or a single image path.",
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=None,
        help="Optional CSV with filename/class_name or filename/label.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_sw/case_vis"),
        help="Directory for exported visualizations.",
    )
    parser.add_argument("--max_images", type=int, default=0, help="Use first N images if > 0.")
    parser.add_argument(
        "--random_sample",
        type=int,
        default=300,
        help="Randomly sample N images from input when --max_images <= 0.",
    )
    parser.add_argument("--sample_seed", type=int, default=20260326)

    parser.add_argument("--win_h", type=int, default=16)
    parser.add_argument("--win_w", type=int, default=16)
    parser.add_argument("--stride_h", type=int, default=8)
    parser.add_argument("--stride_w", type=int, default=8)
    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument("--dbscan_eps", type=float, default=0.01)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--chain_eps", type=float, default=0.0045)
    parser.add_argument("--refined_min_cluster_size", type=int, default=2)
    parser.add_argument("--decision_threshold", type=float, default=0.60)
    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
    if args.dbscan_eps <= 0:
        raise ValueError("--dbscan_eps must be > 0")
    if args.dbscan_min_samples <= 0:
        raise ValueError("--dbscan_min_samples must be > 0")
    if args.chain_eps <= 0:
        raise ValueError("--chain_eps must be > 0")
    if args.refined_min_cluster_size <= 0:
        raise ValueError("--refined_min_cluster_size must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")
    if not (0.0 <= args.decision_threshold <= 1.0):
        raise ValueError("--decision_threshold must be in [0, 1]")

    image_paths = _collect_images(
        path=args.input,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    if not image_paths:
        raise RuntimeError(f"No images found under {args.input}")

    label_map = _load_label_map(args.labels_csv, image_paths)
    missing_labels = [p.name for p in image_paths if p.name not in label_map]
    if missing_labels:
        raise RuntimeError(
            f"Missing labels for {len(missing_labels)} images. Examples: {missing_labels[:10]}"
        )

    rows: List[Dict] = []
    success_count = 0
    failure_count = 0

    for i, image_path in enumerate(image_paths, start=1):
        gt_label = label_map[image_path.name]
        row = run_single_image_visualization(
            image_path=image_path,
            output_dir=args.output_dir,
            gt_label=gt_label,
            win_h=args.win_h,
            win_w=args.win_w,
            stride_h=args.stride_h,
            stride_w=args.stride_w,
            brightness_low_percentile=args.brightness_low_percentile,
            brightness_high_percentile=args.brightness_high_percentile,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            chain_eps=args.chain_eps,
            refined_min_cluster_size=args.refined_min_cluster_size,
            decision_threshold=args.decision_threshold,
        )
        rows.append(row)
        if row["is_success"]:
            success_count += 1
        else:
            failure_count += 1

        if i % 50 == 0 or i == len(image_paths):
            print(f"processed {i}/{len(image_paths)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.output_dir / "summary.json"
    summary_csv = args.output_dir / "summary.csv"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "image_name",
        "image_path",
        "gt_label",
        "prediction",
        "is_success",
        "case_dir",
        "visualization_path",
        "decision_threshold",
        "largest_union_cluster_area_ratio",
        "largest_union_cluster_area_ratio_recomputed",
        "union_area_ratio",
        "union_count",
        "largest_connected_cluster_patch_count",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "min_valid_ratio",
        "min_valid_pixels",
        "dbscan_eps",
        "dbscan_min_samples",
        "chain_eps",
        "refined_min_cluster_size",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in csv_keys})

    metrics = _compute_confusion(rows)
    metrics_json = args.output_dir / "metrics.json"
    metrics_txt = args.output_dir / "metrics.txt"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    metrics_txt.write_text(
        "\n".join(
            [
                f"total={metrics['total']}",
                f"correct={metrics['correct']}",
                f"accuracy={metrics['accuracy']:.6f}",
                f"gt_pure_pred_pure={metrics['confusion_matrix']['gt_pure_pred_pure']}",
                f"gt_pure_pred_mix={metrics['confusion_matrix']['gt_pure_pred_mix']}",
                f"gt_mix_pred_pure={metrics['confusion_matrix']['gt_mix_pred_pure']}",
                f"gt_mix_pred_mix={metrics['confusion_matrix']['gt_mix_pred_mix']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print("[Done]")
    print(f"  images={len(rows)}")
    print(f"  success={success_count}")
    print(f"  failure={failure_count}")
    print(f"  accuracy={metrics['accuracy']:.6f}")
    print(f"  confusion={metrics['confusion_matrix']}")
    print(f"  output_dir={args.output_dir}")
    print(f"  summary_json={summary_json}")
    print(f"  summary_csv={summary_csv}")
    print(f"  metrics_json={metrics_json}")
    print(f"  metrics_txt={metrics_txt}")


if __name__ == "__main__":
    main()
