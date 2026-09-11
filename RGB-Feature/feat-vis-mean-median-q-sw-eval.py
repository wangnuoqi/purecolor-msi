#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from feat_extract_v4 import IMG_SUFFIXES, _collect_images, _read_image_lossless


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
    pixel_norms = np.linalg.norm(pixels, axis=1, keepdims=True)
    safe_pixel_norms = np.where(pixel_norms > eps, pixel_norms, 1.0)
    pixels_unit = pixels / safe_pixel_norms

    mean_vec = pixels_unit.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0

    projections = pixels_unit @ mean_vec / mean_norm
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


def _evaluate_rg_bg(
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
    threshold_points = rg_bg_points[threshold_idx] if threshold_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
    cluster_labels = _dbscan_labels(threshold_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_cluster_local_idx = _largest_cluster_indices(cluster_labels)
    clustered_patch_idx = (
        threshold_idx[largest_cluster_local_idx] if largest_cluster_local_idx.size > 0 else np.empty((0,), dtype=int)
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
    pure_patch_ratio = _safe_div(threshold_patch_count, total_patch_count)
    clustered_patch_ratio = _safe_div(clustered_patch_count, total_patch_count)
    pred_label = "pure" if pure_area_ratio > image_pure_area_threshold else "mix"

    return {
        "pred_label": pred_label,
        "pure_area_ratio": pure_area_ratio,
        "pure_patch_ratio": pure_patch_ratio,
        "clustered_patch_ratio": clustered_patch_ratio,
        "threshold_patch_count": threshold_patch_count,
        "clustered_patch_count": clustered_patch_count,
        "threshold_patch_ids": threshold_idx.tolist(),
        "clustered_patch_ids": clustered_patch_idx.tolist(),
        "threshold_points": threshold_points,
        "largest_cluster_local_idx": largest_cluster_local_idx.tolist(),
        "pure_pixel_mask": pure_pixel_mask,
    }


def _draw_scatter_on_ax(
    ax,
    all_points: np.ndarray,
    threshold_points: np.ndarray,
    largest_cluster_local_idx: Sequence[int],
    title: str,
) -> None:
    if all_points.size > 0:
        ax.scatter(all_points[:, 0], all_points[:, 1], s=12, c="#d9d9d9", linewidths=0.0, alpha=0.55, label="all patches")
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
        overlay[pixel_mask, 3] = 0.28
        ax.imshow(overlay)
    ax.set_title(title)
    ax.set_axis_off()


def _case_lines(
    image_name: str,
    gt_label: str,
    q_ratio_summary: Dict[str, float],
    result: Dict[str, object],
    dbscan_eps: float,
) -> List[str]:
    return [
        f"image: {image_name}",
        f"gt: {gt_label}",
        f"dbscan_eps: {dbscan_eps:.4f}",
        f"q_ratio mean={q_ratio_summary['mean']:.4f}",
        f"q_ratio median={q_ratio_summary['median']:.4f}",
        f"q_ratio min={q_ratio_summary['min']:.4f}",
        f"q_ratio max={q_ratio_summary['max']:.4f}",
        "",
        "[RG/BG clustering]",
        f"pred: {result['pred_label']}",
        f"pure_area_ratio: {float(result['pure_area_ratio']):.4f}",
        f"pure_patch_ratio: {float(result['pure_patch_ratio']):.4f}",
        f"clustered_patch_ratio: {float(result['clustered_patch_ratio']):.4f}",
        f"threshold_patch_count: {int(result['threshold_patch_count'])}",
        f"clustered_patch_count: {int(result['clustered_patch_count'])}",
    ]


def _save_case_png(
    disp_img: np.ndarray,
    image_name: str,
    gt_label: str,
    q_ratio_summary: Dict[str, float],
    rg_bg_points: np.ndarray,
    result: Dict[str, object],
    dbscan_eps: float,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.8), dpi=180)

    axes[0, 0].imshow(disp_img)
    axes[0, 0].set_title("Original")
    axes[0, 0].set_axis_off()

    _draw_scatter_on_ax(
        axes[0, 1],
        all_points=rg_bg_points,
        threshold_points=np.asarray(result["threshold_points"], dtype=np.float64),
        largest_cluster_local_idx=result["largest_cluster_local_idx"],
        title="Scatter: mean R/G, mean B/G",
    )
    _draw_overlay_on_ax(
        axes[1, 0],
        disp_img=disp_img,
        pixel_mask=np.asarray(result["pure_pixel_mask"], dtype=bool),
        title="Overlay: selected pure region",
    )

    axes[1, 1].axis("off")
    info_text = "\n".join(_case_lines(image_name, gt_label, q_ratio_summary, result, dbscan_eps))
    axes[1, 1].text(0.0, 1.0, info_text, va="top", ha="left", fontsize=10, family="monospace")
    axes[1, 1].set_title("Case Info")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _case_html(image_name: str, info_payload: Dict[str, object], image_rel_path: str) -> str:
    info_json = escape(json.dumps(info_payload, ensure_ascii=False, indent=2))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{escape(image_name)} rg-bg case</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; color: #1f2937; }}
    img {{ max-width: 100%; border: 1px solid #d1d5db; background: #f8fafc; }}
    pre {{ background: #f3f4f6; padding: 12px; overflow: auto; border: 1px solid #d1d5db; }}
  </style>
</head>
<body>
  <h1>{escape(image_name)}</h1>
  <img src="{escape(image_rel_path)}" alt="case" />
  <h2>Info JSON</h2>
  <pre>{info_json}</pre>
</body>
</html>
"""


def _process_single_image(
    image_path: Path,
    gt_label: str,
    images_dir: Path,
    metadata_dir: Path,
    metric_threshold: float,
    image_pure_area_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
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
    result = _evaluate_rg_bg(
        rg_bg_points=rg_bg_points,
        q_ratios=q_ratios,
        patch_bboxes=patch_bboxes,
        image_shape=img.shape[:2],
        metric_threshold=metric_threshold,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        image_pure_area_threshold=image_pure_area_threshold,
    )

    q_ratio_summary = {
        "mean": float(q_ratios.mean()) if q_ratios.size > 0 else 0.0,
        "median": float(np.median(q_ratios)) if q_ratios.size > 0 else 0.0,
        "min": float(q_ratios.min()) if q_ratios.size > 0 else 0.0,
        "max": float(q_ratios.max()) if q_ratios.size > 0 else 0.0,
    }

    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    case_png = images_dir / f"{stem}.png"
    _save_case_png(
        disp_img=disp_img,
        image_name=image_path.name,
        gt_label=gt_label,
        q_ratio_summary=q_ratio_summary,
        rg_bg_points=rg_bg_points,
        result=result,
        dbscan_eps=dbscan_eps,
        out_path=case_png,
    )

    info_json_path = metadata_dir / f"{stem}.json"
    info_html_path = metadata_dir / f"{stem}.html"
    info_payload = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "gt_label": gt_label,
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "total_patch_count": int(q_ratios.size),
        "q_ratio_summary": q_ratio_summary,
        "rg_bg": {
            "pred_label": result["pred_label"],
            "pure_area_ratio": float(result["pure_area_ratio"]),
            "pure_patch_ratio": float(result["pure_patch_ratio"]),
            "clustered_patch_ratio": float(result["clustered_patch_ratio"]),
            "threshold_patch_count": int(result["threshold_patch_count"]),
            "clustered_patch_count": int(result["clustered_patch_count"]),
            "threshold_patch_ids": result["threshold_patch_ids"],
            "clustered_patch_ids": result["clustered_patch_ids"],
        },
        "artifacts": {
            "case_png": str(case_png),
            "info_json": str(info_json_path),
            "info_html": str(info_html_path),
        },
    }
    info_json_path.write_text(json.dumps(info_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    info_html_path.write_text(_case_html(image_path.name, info_payload, f"../images/{stem}.png"), encoding="utf-8")

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "gt_label": gt_label,
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "total_patch_count": int(q_ratios.size),
        "q_ratio_mean": q_ratio_summary["mean"],
        "q_ratio_median": q_ratio_summary["median"],
        "q_ratio_min": q_ratio_summary["min"],
        "q_ratio_max": q_ratio_summary["max"],
        "pred_label": result["pred_label"],
        "pure_area_ratio": float(result["pure_area_ratio"]),
        "pure_patch_ratio": float(result["pure_patch_ratio"]),
        "clustered_patch_ratio": float(result["clustered_patch_ratio"]),
        "is_correct": int(result["pred_label"] == gt_label),
        "images_dir": str(images_dir),
        "metadata_dir": str(metadata_dir),
        "case_png": str(case_png),
        "info_html": str(info_html_path),
    }


def _write_summary(rows: List[Dict[str, object]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = [
        "image_name",
        "image_path",
        "gt_label",
        "metric_threshold",
        "image_pure_area_threshold",
        "dbscan_eps",
        "dbscan_min_samples",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "total_patch_count",
        "q_ratio_mean",
        "q_ratio_median",
        "q_ratio_min",
        "q_ratio_max",
        "pred_label",
        "pure_area_ratio",
        "pure_patch_ratio",
        "clustered_patch_ratio",
        "is_correct",
        "images_dir",
        "metadata_dir",
        "case_png",
        "info_html",
    ]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def _compute_metrics(rows: List[Dict[str, object]]) -> Dict[str, object]:
    total = len(rows)
    correct = sum(int(bool(row["is_correct"])) for row in rows)

    pure_rows = [row for row in rows if row["gt_label"] == "pure"]
    mix_rows = [row for row in rows if row["gt_label"] == "mix"]
    pure_correct = sum(int(bool(row["is_correct"])) for row in pure_rows)
    mix_correct = sum(int(bool(row["is_correct"])) for row in mix_rows)

    tp_mix = sum(int(row["gt_label"] == "mix" and row["pred_label"] == "mix") for row in rows)
    fn_mix = sum(int(row["gt_label"] == "mix" and row["pred_label"] == "pure") for row in rows)
    fp_mix = sum(int(row["gt_label"] == "pure" and row["pred_label"] == "mix") for row in rows)
    tn_mix = sum(int(row["gt_label"] == "pure" and row["pred_label"] == "pure") for row in rows)

    return {
        "count_all": int(total),
        "count_pure": int(len(pure_rows)),
        "count_mix": int(len(mix_rows)),
        "accuracy_all": _safe_div(correct, total),
        "accuracy_pure": _safe_div(pure_correct, len(pure_rows)),
        "accuracy_mix": _safe_div(mix_correct, len(mix_rows)),
        "mix_precision": _safe_div(tp_mix, tp_mix + fp_mix),
        "mix_recall": _safe_div(tp_mix, tp_mix + fn_mix),
        "mix_f1": _safe_div(2 * tp_mix, 2 * tp_mix + fp_mix + fn_mix),
        "confusion_matrix": {
            "gt_mix_pred_mix": int(tp_mix),
            "gt_mix_pred_pure": int(fn_mix),
            "gt_pure_pred_mix": int(fp_mix),
            "gt_pure_pred_pure": int(tn_mix),
        },
    }


def _write_metrics(rows: List[Dict[str, object]], out_dir: Path) -> None:
    metrics = _compute_metrics(rows)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    cm = metrics["confusion_matrix"]
    lines = [
        "[Overall Metrics]",
        f"count_all={metrics['count_all']}",
        f"count_pure={metrics['count_pure']}",
        f"count_mix={metrics['count_mix']}",
        f"accuracy_all={metrics['accuracy_all']:.6f}",
        f"accuracy_pure={metrics['accuracy_pure']:.6f}",
        f"accuracy_mix={metrics['accuracy_mix']:.6f}",
        f"mix_precision={metrics['mix_precision']:.6f}",
        f"mix_recall={metrics['mix_recall']:.6f}",
        f"mix_f1={metrics['mix_f1']:.6f}",
        "[Confusion Matrix]",
        f"gt_mix_pred_mix={cm['gt_mix_pred_mix']}",
        f"gt_mix_pred_pure={cm['gt_mix_pred_pure']}",
        f"gt_pure_pred_mix={cm['gt_pure_pred_mix']}",
        f"gt_pure_pred_pure={cm['gt_pure_pred_pure']}",
    ]
    (out_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_eval(args: argparse.Namespace, dbscan_eps: float) -> Path:
    image_paths = _collect_images(
        path=args.input_dir,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    image_paths = [p for p in image_paths if p.suffix.lower() in IMG_SUFFIXES]
    if not image_paths:
        raise RuntimeError(f"No images found under {args.input_dir}")

    label_map = _load_label_map(args.labels_csv, image_paths)
    missing_labels = [p.name for p in image_paths if p.name not in label_map]
    if missing_labels:
        raise RuntimeError(
            f"Missing labels for {len(missing_labels)} images under {args.input_dir}. "
            f"Examples: {missing_labels[:10]}"
        )

    eps_dir = args.output_dir / f"eps-{dbscan_eps:.3f}"
    images_dir = eps_dir / "images"
    metadata_dir = eps_dir / "metadata"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    if metadata_dir.exists():
        shutil.rmtree(metadata_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for idx, image_path in enumerate(image_paths, start=1):
        row = _process_single_image(
            image_path=image_path,
            gt_label=label_map[image_path.name],
            images_dir=images_dir,
            metadata_dir=metadata_dir,
            metric_threshold=args.metric_threshold,
            image_pure_area_threshold=args.image_pure_area_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            win_h=args.win_h,
            win_w=args.win_w,
            stride_h=args.stride_h,
            stride_w=args.stride_w,
        )
        rows.append(row)
        if idx % 25 == 0 or idx == len(image_paths):
            print(f"eps={dbscan_eps:.3f} processed {idx}/{len(image_paths)}")

    _write_summary(rows, eps_dir)
    _write_metrics(rows, eps_dir)
    metrics = _compute_metrics(rows)
    print(
        f"eps={dbscan_eps:.3f} accuracy_all={metrics['accuracy_all']:.6f} "
        f"accuracy_pure={metrics['accuracy_pure']:.6f} accuracy_mix={metrics['accuracy_mix']:.6f}"
    )
    return eps_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate q-ratio + DBSCAN with RG/BG coordinates only. "
            "Exports only rg/bg visualizations and summaries."
        )
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf/labels.csv"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/mean-median-vis/testinput-blf-q-proj-sw/rg-coord-norm"),
    )
    parser.add_argument("--metric_threshold", type=float, default=1.1)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--dbscan_eps", type=float, default=0.007)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260421)
    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"--input_dir not found: {args.input_dir}")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if args.dbscan_min_samples <= 0:
        raise ValueError("--dbscan_min_samples must be > 0")
    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
    if args.dbscan_eps <= 0:
        raise ValueError("--dbscan_eps must be > 0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated_dirs = [str(_run_eval(args, float(args.dbscan_eps)))]

    print("generated_dirs=" + json.dumps(generated_dirs, ensure_ascii=False))


if __name__ == "__main__":
    main()
