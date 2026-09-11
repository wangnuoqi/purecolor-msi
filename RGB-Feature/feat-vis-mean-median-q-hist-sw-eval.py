#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from feat_extract_v4 import IMG_SUFFIXES, _patch_edges, _collect_images, _read_image_lossless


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


def _infer_label_from_name(name: str) -> Optional[str]:
    low = name.lower()
    if low.startswith("pure_"):
        return "pure"
    if low.startswith("mix_"):
        return "mix"
    return None


def _load_label_map(labels_csv: Path, image_paths: List[Path]) -> Dict[str, str]:
    label_map: Dict[str, str] = {}
    name_set = {p.name for p in image_paths}

    if labels_csv.exists():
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
        inferred = _infer_label_from_name(path.name)
        if inferred is not None:
            label_map[path.name] = inferred

    return label_map


def _safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def _sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)

    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def _patch_q_ratio(pixels_rgb: np.ndarray, eps: float = 1e-12) -> float:
    if pixels_rgb.shape[0] == 0:
        return 0.0

    pixels = pixels_rgb.astype(np.float64, copy=False)
    mean_vec = pixels.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0

    projections = pixels @ mean_vec / mean_norm
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


def _patch_rg_bg_coord(pixels_rgb: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    if pixels_rgb.shape[0] == 0:
        return np.zeros((2,), dtype=np.float64)

    pixels = pixels_rgb.astype(np.float64, copy=False)
    g = pixels[:, 1]
    safe_g = np.where(np.abs(g) > eps, g, eps)
    feat = np.empty((pixels.shape[0], 2), dtype=np.float64)
    feat[:, 0] = pixels[:, 0] / safe_g
    feat[:, 1] = pixels[:, 2] / safe_g
    return feat.mean(axis=0)


def _extract_patch_metrics(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]]:
    h, w = img.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)

    q_ratios: List[float] = []
    rg_bg_points: List[np.ndarray] = []
    patch_bboxes: List[Tuple[int, int, int, int]] = []

    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = img[y0i:y1, x0i:x1, :3]
            pixels = patch.reshape(-1, 3)
            q_ratios.append(_patch_q_ratio(pixels))
            rg_bg_points.append(_patch_rg_bg_coord(pixels))
            patch_bboxes.append((x0i, y0i, x1, y1))

    return (
        np.asarray(q_ratios, dtype=np.float64),
        np.asarray(rg_bg_points, dtype=np.float64),
        patch_bboxes,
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


def _pixel_coverage_mask(
    image_shape: Sequence[int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_indices: Sequence[int],
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    pixel_mask = np.zeros((h, w), dtype=bool)
    for idx in selected_patch_indices:
        idx = int(idx)
        if idx < 0 or idx >= len(patch_bboxes):
            continue
        x0, y0, x1, y1 = patch_bboxes[idx]
        pixel_mask[y0:y1, x0:x1] = True
    return pixel_mask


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


def _evaluate_stage1(
    rg_bg_points: np.ndarray,
    q_ratios: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    image_shape: Sequence[int],
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    image_pure_area_threshold: float,
) -> Dict[str, object]:
    threshold_idx = np.where(q_ratios < metric_threshold)[0]
    threshold_points = (
        rg_bg_points[threshold_idx]
        if threshold_idx.size > 0
        else np.zeros((0, 2), dtype=np.float64)
    )
    cluster_labels = _dbscan_labels(threshold_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_cluster_local_idx = _largest_cluster_indices(cluster_labels)
    clustered_patch_idx = (
        threshold_idx[largest_cluster_local_idx]
        if largest_cluster_local_idx.size > 0
        else np.empty((0,), dtype=int)
    )

    pure_pixel_mask = _pixel_coverage_mask(
        image_shape=image_shape,
        patch_bboxes=patch_bboxes,
        selected_patch_indices=clustered_patch_idx.tolist(),
    )

    total_patch_count = int(q_ratios.size)
    threshold_patch_count = int(threshold_idx.size)
    clustered_patch_count = int(clustered_patch_idx.size)
    pure_area = float(np.sum(pure_pixel_mask))
    total_area = float(int(image_shape[0]) * int(image_shape[1]))
    pure_area_ratio = _safe_div(pure_area, total_area)
    pred_label = "pure" if pure_area_ratio > image_pure_area_threshold else "mix"

    return {
        "pred_label": pred_label,
        "pure_area_ratio": pure_area_ratio,
        "pure_patch_ratio": _safe_div(threshold_patch_count, total_patch_count),
        "clustered_patch_ratio": _safe_div(clustered_patch_count, total_patch_count),
        "pure_area": pure_area,
        "total_area": total_area,
        "threshold_patch_count": threshold_patch_count,
        "clustered_patch_count": clustered_patch_count,
        "total_patch_count": total_patch_count,
        "threshold_patch_ids": threshold_idx.tolist(),
        "clustered_patch_ids": clustered_patch_idx.tolist(),
        "threshold_points": threshold_points,
        "largest_cluster_local_idx": largest_cluster_local_idx.tolist(),
        "pure_pixel_mask": pure_pixel_mask,
    }


def split_into_patches(
    img: np.ndarray,
    patch_size: int,
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], Tuple[int, int]]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, patch_size)
    xs = _patch_edges(w, patch_size)

    patches: List[np.ndarray] = []
    boxes: List[Tuple[int, int, int, int]] = []
    for gy in range(len(ys) - 1):
        for gx in range(len(xs) - 1):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            patches.append(img[y0:y1, x0:x1].copy())
            boxes.append((x0, y0, x1, y1))
    return patches, boxes, (len(ys) - 1, len(xs) - 1)


def shuffle_and_reassemble(img: np.ndarray, patch_size: int, seed: int) -> np.ndarray:
    patches, boxes, _ = split_into_patches(img, patch_size)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(patches))

    shuffled = np.empty_like(img)
    for dst_idx, src_idx in enumerate(permutation):
        x0, y0, x1, y1 = boxes[dst_idx]
        src_patch = patches[int(src_idx)]
        if src_patch.shape[:2] != (y1 - y0, x1 - x0):
            raise ValueError("Patch shape mismatch during reassembly")
        shuffled[y0:y1, x0:x1] = src_patch

    return shuffled


def compute_patch_histograms(
    img: np.ndarray,
    patch_size: int,
    bins: int,
) -> np.ndarray:
    patches, _, _ = split_into_patches(img, patch_size)
    patch_hists: List[np.ndarray] = []

    for patch in patches:
        hist_parts: List[np.ndarray] = []
        for ch in range(3):
            hist, _ = np.histogram(
                patch[..., ch].reshape(-1),
                bins=bins,
                range=(0, 256),
            )
            hist_parts.append(hist.astype(np.float64))

        patch_hist = np.concatenate(hist_parts, axis=0)
        total = float(patch_hist.sum())
        if total > 0.0:
            patch_hist /= total
        patch_hists.append(patch_hist)

    return np.stack(patch_hists, axis=0)


def bhattacharyya_matrices(histograms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = histograms.shape[0]
    bc = np.zeros((n, n), dtype=np.float64)
    bd = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            coeff = float(np.sum(np.sqrt(histograms[i] * histograms[j])))
            coeff = float(np.clip(coeff, 1e-12, 1.0))
            bc[i, j] = coeff
            bd[i, j] = float(-np.log(coeff))

    return bc, bd


def _seed_from_name(name: str, base_seed: int) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return (base_seed + offset) % (2**32)


def _compute_bd_mean(
    img: np.ndarray,
    image_name: str,
    shuffle_patch_size: int,
    analysis_patch_size: int,
    bins: int,
    base_seed: int,
) -> float:
    seed = _seed_from_name(Path(image_name).stem, base_seed)
    shuffled_img = shuffle_and_reassemble(img, patch_size=shuffle_patch_size, seed=seed)
    patch_hists = compute_patch_histograms(
        shuffled_img,
        patch_size=analysis_patch_size,
        bins=bins,
    )
    _, bd = bhattacharyya_matrices(patch_hists)
    mask = ~np.eye(bd.shape[0], dtype=bool)
    bd_offdiag = bd[mask]
    return float(bd_offdiag.mean()) if bd_offdiag.size else 0.0


def _draw_scatter_on_ax(
    ax,
    all_points: np.ndarray,
    threshold_points: np.ndarray,
    largest_cluster_local_idx: Sequence[int],
    title: str,
) -> None:
    if all_points.size > 0:
        ax.scatter(
            all_points[:, 0],
            all_points[:, 1],
            s=12,
            c="#d9d9d9",
            linewidths=0.0,
            alpha=0.55,
            label="all patches",
        )
    if threshold_points.size > 0:
        ax.scatter(
            threshold_points[:, 0],
            threshold_points[:, 1],
            s=18,
            c="#457b9d",
            linewidths=0.0,
            alpha=0.85,
            label="threshold patches",
        )
    if largest_cluster_local_idx:
        keep_idx = np.asarray(largest_cluster_local_idx, dtype=int)
        kept = threshold_points[keep_idx]
        ax.scatter(
            kept[:, 0],
            kept[:, 1],
            s=26,
            c="#c1121f",
            linewidths=0.0,
            alpha=0.95,
            label="largest DBSCAN cluster",
        )
    ax.set_xlabel("mean R / G")
    ax.set_ylabel("mean B / G")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
    ax.legend(loc="best", fontsize=8)


def _draw_overlay_on_ax(ax, disp_img: np.ndarray, pixel_mask: np.ndarray, title: str) -> None:
    h, w = disp_img.shape[:2]
    ax.imshow(disp_img)
    if pixel_mask.any():
        overlay = np.zeros((h, w, 4), dtype=np.float32)
        overlay[pixel_mask, 0] = 1.0
        overlay[pixel_mask, 3] = 0.30
        ax.imshow(overlay)
    ax.set_title(title)
    ax.set_axis_off()


def _failure_case_lines(row: Dict[str, object]) -> List[str]:
    bd_mean = row["bd_mean"]
    bd_text = "None" if bd_mean is None else f"{float(bd_mean):.4f}"
    return [
        f"image: {row['image_name']}",
        f"gt: {row['gt_label']}",
        f"stage1_pred: {row['pred_label_stage1']}",
        f"final_pred: {row['pred_label_final']}",
        f"is_correct: {int(row['is_correct_final'])}",
        "",
        "[stage1 q + rg/bg dbscan]",
        f"metric_threshold: {float(row['metric_threshold']):.4f}",
        f"image_pure_area_threshold: {float(row['image_pure_area_threshold']):.4f}",
        f"dbscan_eps: {float(row['dbscan_eps']):.4f}",
        f"dbscan_min_samples: {int(row['dbscan_min_samples'])}",
        f"pure_area_ratio: {float(row['pure_area_ratio']):.4f}",
        f"pure_patch_ratio: {float(row['pure_patch_ratio']):.4f}",
        f"clustered_patch_ratio: {float(row['clustered_patch_ratio']):.4f}",
        f"threshold_patch_count: {int(row['threshold_patch_count'])}",
        f"clustered_patch_count: {int(row['clustered_patch_count'])}",
        f"total_patch_count: {int(row['total_patch_count'])}",
        f"q_ratio_mean: {float(row['q_ratio_mean']):.4f}",
        f"q_ratio_median: {float(row['q_ratio_median']):.4f}",
        f"q_ratio_min: {float(row['q_ratio_min']):.4f}",
        f"q_ratio_max: {float(row['q_ratio_max']):.4f}",
        "",
        "[stage2 hist]",
        f"hist_applied: {bool(row['hist_applied'])}",
        f"hist_flipped: {bool(row['hist_flipped'])}",
        f"hist_bd_threshold: {float(row['hist_bd_threshold']):.4f}",
        f"bd_mean: {bd_text}",
    ]


def _save_failure_case_png(
    disp_img: np.ndarray,
    rg_bg_points: np.ndarray,
    stage1: Dict[str, object],
    row: Dict[str, object],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.8), dpi=180)

    axes[0, 0].imshow(disp_img)
    axes[0, 0].set_title("Original: min-max norm + gamma")
    axes[0, 0].set_axis_off()

    _draw_scatter_on_ax(
        axes[0, 1],
        all_points=rg_bg_points,
        threshold_points=np.asarray(stage1["threshold_points"], dtype=np.float64),
        largest_cluster_local_idx=stage1["largest_cluster_local_idx"],
        title="Scatter: mean R/G, mean B/G",
    )
    _draw_overlay_on_ax(
        axes[1, 0],
        disp_img=disp_img,
        pixel_mask=np.asarray(stage1["pure_pixel_mask"], dtype=bool),
        title=f"Overlay: final pure area ratio = {float(row['pure_area_ratio']):.4f}",
    )

    axes[1, 1].axis("off")
    info_text = "\n".join(_failure_case_lines(row))
    axes[1, 1].text(0.0, 1.0, info_text, va="top", ha="left", fontsize=10, family="monospace")
    axes[1, 1].set_title("Case Info")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _confusion_counts(rows: Sequence[Dict[str, object]], pred_key: str) -> Dict[str, int]:
    tp = sum(1 for row in rows if row["gt_label"] == "mix" and row[pred_key] == "mix")
    tn = sum(1 for row in rows if row["gt_label"] == "pure" and row[pred_key] == "pure")
    fp = sum(1 for row in rows if row["gt_label"] == "pure" and row[pred_key] == "mix")
    fn = sum(1 for row in rows if row["gt_label"] == "mix" and row[pred_key] == "pure")
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _build_summary(
    rows: Sequence[Dict[str, object]],
    metric_threshold: float,
    image_pure_area_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    bd_threshold: float,
) -> Dict[str, object]:
    total = len(rows)
    correct = sum(int(row["is_correct_final"]) for row in rows)
    pure_total = sum(1 for row in rows if row["gt_label"] == "pure")
    mix_total = sum(1 for row in rows if row["gt_label"] == "mix")
    pure_correct = sum(
        1 for row in rows if row["gt_label"] == "pure" and row["pred_label_final"] == "pure"
    )
    mix_correct = sum(
        1 for row in rows if row["gt_label"] == "mix" and row["pred_label_final"] == "mix"
    )
    confusion = _confusion_counts(rows, pred_key="pred_label_final")
    mix_precision = _safe_div(confusion["tp"], confusion["tp"] + confusion["fp"])
    mix_recall = _safe_div(confusion["tp"], confusion["tp"] + confusion["fn"])
    mix_f1 = _safe_div(2.0 * mix_precision * mix_recall, mix_precision + mix_recall)
    flipped_rows = [
        row for row in rows
        if row["pred_label_stage1"] == "mix" and row["pred_label_final"] == "pure"
    ]

    return {
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "bd_threshold": float(bd_threshold),
        "total_images": int(total),
        "accuracy_all": _safe_div(correct, total),
        "accuracy_pure": _safe_div(pure_correct, pure_total),
        "accuracy_mix": _safe_div(mix_correct, mix_total),
        "mix_precision": mix_precision,
        "mix_recall": mix_recall,
        "mix_f1": mix_f1,
        "confusion_matrix": {
            "labels": ["pure", "mix"],
            "rows_gt_cols_pred": [
                [confusion["tn"], confusion["fp"]],
                [confusion["fn"], confusion["tp"]],
            ],
            "pure_as_pure": confusion["tn"],
            "pure_as_mix": confusion["fp"],
            "mix_as_pure": confusion["fn"],
            "mix_as_mix": confusion["tp"],
        },
        "stage1_mix_count": int(sum(1 for row in rows if row["pred_label_stage1"] == "mix")),
        "hist_flipped_to_pure_count": int(len(flipped_rows)),
        "flipped_gt_pure_count": int(sum(1 for row in flipped_rows if row["gt_label"] == "pure")),
        "flipped_gt_mix_count": int(sum(1 for row in flipped_rows if row["gt_label"] == "mix")),
    }


def _process_single_image(
    image_path: Path,
    gt_label: str,
    failure_case_dir: Optional[Path],
    metric_threshold: float,
    image_pure_area_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    hist_bd_threshold: float,
    shuffle_patch_size: int,
    analysis_patch_size: int,
    hist_bins: int,
    hist_seed: int,
) -> Dict[str, object]:
    img = _read_image_lossless(image_path)
    disp_img = _normalize_for_display(img, gamma=2.2)
    q_ratios, rg_bg_points, patch_bboxes = _extract_patch_metrics(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    stage1 = _evaluate_stage1(
        rg_bg_points=rg_bg_points,
        q_ratios=q_ratios,
        patch_bboxes=patch_bboxes,
        image_shape=img.shape[:2],
        metric_threshold=metric_threshold,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        image_pure_area_threshold=image_pure_area_threshold,
    )

    bd_mean: Optional[float] = None
    pred_label_final = str(stage1["pred_label"])
    hist_applied = False
    hist_flipped = False

    if pred_label_final == "mix":
        hist_applied = True
        bd_mean = _compute_bd_mean(
            img=img,
            image_name=image_path.name,
            shuffle_patch_size=shuffle_patch_size,
            analysis_patch_size=analysis_patch_size,
            bins=hist_bins,
            base_seed=hist_seed,
        )
        if bd_mean < hist_bd_threshold:
            pred_label_final = "pure"
            hist_flipped = True

    row = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "gt_label": gt_label,
        "pred_label_stage1": str(stage1["pred_label"]),
        "pred_label_final": pred_label_final,
        "is_correct_final": int(pred_label_final == gt_label),
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "hist_bd_threshold": float(hist_bd_threshold),
        "hist_applied": hist_applied,
        "hist_flipped": hist_flipped,
        "hist_shuffle_patch_size": int(shuffle_patch_size),
        "hist_analysis_patch_size": int(analysis_patch_size),
        "hist_bins": int(hist_bins),
        "hist_seed": int(hist_seed),
        "bd_mean": bd_mean,
        "pure_area_ratio": float(stage1["pure_area_ratio"]),
        "pure_area": float(stage1["pure_area"]),
        "total_area": float(stage1["total_area"]),
        "pure_patch_ratio": float(stage1["pure_patch_ratio"]),
        "clustered_patch_ratio": float(stage1["clustered_patch_ratio"]),
        "threshold_patch_count": int(stage1["threshold_patch_count"]),
        "clustered_patch_count": int(stage1["clustered_patch_count"]),
        "total_patch_count": int(stage1["total_patch_count"]),
        "q_ratio_mean": float(q_ratios.mean()) if q_ratios.size > 0 else 0.0,
        "q_ratio_median": float(np.median(q_ratios)) if q_ratios.size > 0 else 0.0,
        "q_ratio_min": float(q_ratios.min()) if q_ratios.size > 0 else 0.0,
        "q_ratio_max": float(q_ratios.max()) if q_ratios.size > 0 else 0.0,
    }

    if failure_case_dir is not None and int(row["is_correct_final"]) == 0:
        stem = image_path.stem
        case_png = failure_case_dir / f"{stem}.png"
        case_json = failure_case_dir / f"{stem}.json"
        _save_failure_case_png(
            disp_img=disp_img,
            rg_bg_points=rg_bg_points,
            stage1=stage1,
            row=row,
            out_path=case_png,
        )
        case_json.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate q-ratio + rg/bg DBSCAN, then flip predicted-mix images to pure when histogram bd_mean is below threshold."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=None,
        help="Optional labels csv. Defaults to input_dir/labels.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/mean-median-vis/testinput-blf-q-hist-sw-eval"),
    )
    parser.add_argument("--metric_threshold", type=float, default=2.2)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--dbscan_eps", type=float, default=0.007)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)
    parser.add_argument("--hist_bd_threshold", type=float, default=0.1)
    parser.add_argument("--hist_shuffle_patch_size", type=int, default=8)
    parser.add_argument("--hist_analysis_patch_size", type=int, default=16)
    parser.add_argument("--hist_bins", type=int, default=32)
    parser.add_argument("--hist_seed", type=int, default=20260420)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260326)
    parser.add_argument(
        "--no_save_failure_cases",
        action="store_true",
        help="Disable saving failure-case figures and json files.",
    )
    args = parser.parse_args()

    image_paths = _collect_images(
        args.input_dir,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found under: {args.input_dir}")

    labels_csv = args.labels_csv if args.labels_csv is not None else args.input_dir / "labels.csv"
    label_map = _load_label_map(labels_csv, image_paths)
    eval_images = [p for p in image_paths if p.name in label_map]
    if not eval_images:
        raise RuntimeError("No labeled images found for evaluation.")

    rows: List[Dict[str, object]] = []
    failure_case_dir = None if args.no_save_failure_cases else (args.output_dir / "failure_cases")
    for image_path in eval_images:
        row = _process_single_image(
            image_path=image_path,
            gt_label=label_map[image_path.name],
            failure_case_dir=failure_case_dir,
            metric_threshold=args.metric_threshold,
            image_pure_area_threshold=args.image_pure_area_threshold,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            win_h=args.win_h,
            win_w=args.win_w,
            stride_h=args.stride_h,
            stride_w=args.stride_w,
            hist_bd_threshold=args.hist_bd_threshold,
            shuffle_patch_size=args.hist_shuffle_patch_size,
            analysis_patch_size=args.hist_analysis_patch_size,
            hist_bins=args.hist_bins,
            hist_seed=args.hist_seed,
        )
        rows.append(row)

    summary = _build_summary(
        rows=rows,
        metric_threshold=args.metric_threshold,
        image_pure_area_threshold=args.image_pure_area_threshold,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        bd_threshold=args.hist_bd_threshold,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "rows.json"
    summary_path = args.output_dir / "summary.json"
    rows_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
