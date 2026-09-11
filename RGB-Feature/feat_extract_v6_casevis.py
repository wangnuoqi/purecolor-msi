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

# 从 v4 导入基础的固定尺寸分块和读取工具
from feat_extract_v4 import (
    IMG_SUFFIXES,
    _collect_images,
    _dbscan_labels,
    _global_mid_brightness_mask,
    _largest_cluster_indices,
    _read_image_lossless,
    extract_patch_features,
)

# ---------------------------------------------------------
# V4 辅助函数：标签与路径处理
# ---------------------------------------------------------
def _normalize_label(raw: str) -> Optional[str]:
    txt = str(raw).strip().lower()
    if txt.startswith("pure"):
        return "pure"
    if txt.startswith("mix"):
        return "mix"
    if txt in {"0"}:
        return "pure"
    if txt in {"1"}:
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

# ---------------------------------------------------------
# V6 核心聚类逻辑 (移除直径约束版)
# ---------------------------------------------------------
def _refine_only_largest_raw_cluster_by_second_dbscan_no_diam(
    points: np.ndarray,
    dbscan_eps: float,
    dbscan_min_samples: int,
    chain_eps: float,
    refined_min_cluster_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v6 双重 DBSCAN 逻辑，但去除了 _drop_farthest_points_until_diameter_ok"""
    # 1. 第一次粗聚类 (Raw DBSCAN)
    raw_labels = _dbscan_labels(points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    refined_labels = np.full(points.shape[0], -1, dtype=int)
    kept_mask = np.zeros(points.shape[0], dtype=bool)

    # 对齐 v4：第一次聚类后的最大簇按 patch 数量选择
    raw_largest_idx = _largest_cluster_indices(raw_labels)
    if raw_largest_idx.size == 0:
        return raw_labels, refined_labels, kept_mask

    raw_largest_points = points[raw_largest_idx]
    
    # 2. 第二次精炼聚类 (Refined DBSCAN)
    refined_local_labels = _dbscan_labels(
        raw_largest_points,
        eps=chain_eps,
        min_samples=refined_min_cluster_size,
    )
    
    next_label = 0
    cluster_ids = np.unique(refined_local_labels[refined_local_labels >= 0])
    for cid in cluster_ids.tolist():
        comp_local = np.where(refined_local_labels == cid)[0]
        comp_idx = raw_largest_idx[comp_local]
        
        if comp_idx.size < refined_min_cluster_size:
            continue

        # 直接保留，不进行直径过滤
        kept_mask[comp_idx] = True
        refined_labels[comp_idx] = next_label
        next_label += 1

    return raw_labels, refined_labels, kept_mask

# ---------------------------------------------------------
# V4 可视化与批量分析工具
# ---------------------------------------------------------
def _normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    if np.issubdtype(img.dtype, np.integer):
        buf = img.astype(np.float32)
    else:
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
    selected_patch_ids: Sequence[int],
    overlay_title: str,
) -> None:
    h, w = img.shape[:2]
    ax.imshow(img)

    y_edges = sorted({0, h} | {int(feat.bbox[1]) for feat in patch_feats} | {int(feat.bbox[3]) for feat in patch_feats})
    x_edges = sorted({0, w} | {int(feat.bbox[0]) for feat in patch_feats} | {int(feat.bbox[2]) for feat in patch_feats})

    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    if brightness_mask.shape[:2] == img.shape[:2]:
        overlay_black = np.zeros((h, w, 4), dtype=np.float32)
        masked = ~brightness_mask
        overlay_black[masked, 3] = 0.45
        ax.imshow(overlay_black)

    selected_mask = np.zeros((h, w), dtype=bool)
    for pid in selected_patch_ids:
        if pid < 0 or pid >= len(patch_feats):
            continue
        x0, y0, x1, y1 = patch_feats[pid].bbox
        selected_mask[y0:y1, x0:x1] = True

    if selected_mask.any():
        overlay_red = np.zeros((h, w, 4), dtype=np.float32)
        overlay_red[selected_mask, 0] = 1.0
        overlay_red[selected_mask, 3] = 0.28
        ax.imshow(overlay_red)

    ax.set_title(overlay_title)
    ax.set_axis_off()

def _plot_overlay_with_scatter(
    disp_img: np.ndarray,
    patch_feats: Sequence,
    brightness_mask: np.ndarray,
    selected_patch_ids: Sequence[int],
    patch_size: int,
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
        selected_patch_ids=selected_patch_ids,
        overlay_title=f"{patch_size}x{patch_size} patch grid + selected union",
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

    for ax, subtitle in ((ax_mean, "mean rg (Refined)"), (ax_median, "median rg (Refined)")):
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

# ---------------------------------------------------------
# 核心执行函数 (混合版)
# ---------------------------------------------------------
def run_single_image_hybrid(
    image_path: Path,
    output_dir: Path,
    gt_label: str,
    patch_size: int,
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

    # 1. 提取特征 (对齐 v4 的 patch_size 策略)
    patch_feats = extract_patch_features(
        img=img,
        patch_size=patch_size,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )
    
    # 获取有效面积；ratio 仍然按 valid_area 计算
    valid_patch_areas = np.asarray([x.valid_area for x in patch_feats], dtype=np.int64)
    total_valid_area = int(valid_patch_areas.sum())

    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)

    # 2. 应用 v6 双重 DBSCAN 聚类算法 (已去除直径过滤)
    _, labels_mean_refined, _ = _refine_only_largest_raw_cluster_by_second_dbscan_no_diam(
        points=mean_points,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
    )
    _, labels_median_refined, _ = _refine_only_largest_raw_cluster_by_second_dbscan_no_diam(
        points=median_points,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
    )

    # 3. 对齐 v4：精炼后的最大簇也按 patch 数量选择，再取交集
    idx_mean = _largest_cluster_indices(labels_mean_refined)
    idx_median = _largest_cluster_indices(labels_median_refined)
    union_idx = sorted(set(idx_mean.tolist()) & set(idx_median.tolist()))

    # 4. 计算 Ratio (严格使用 valid_area)
    union_valid_area = int(valid_patch_areas[np.asarray(union_idx, dtype=int)].sum()) if union_idx else 0
    union_area_ratio = float(union_valid_area / max(total_valid_area, 1))
    
    # 预测分类
    pred = "pure" if union_area_ratio >= decision_threshold else "mix"
    case_dir = output_dir / _case_subdir(gt_label, pred)
    combo_path = case_dir / f"{image_path.stem}_combo_hybrid.png"

    title = (
        f"gt={gt_label}, pred={pred}, union_valid_ratio={union_area_ratio:.4f}\n"
        f"patch={patch_size}x{patch_size}, db_eps={dbscan_eps}, chain_eps={chain_eps}"
    )
    
    # 输出 Combo 可视化图 (散点图颜色将反映"精炼后"的结果)
    _plot_overlay_with_scatter(
        disp_img=disp_img,
        patch_feats=patch_feats,
        brightness_mask=brightness_mask,
        selected_patch_ids=union_idx,
        patch_size=patch_size,
        mean_points=mean_points,
        median_points=median_points,
        labels_mean=labels_mean_refined,
        labels_median=labels_median_refined,
        union_idx=union_idx,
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
        "union_area_ratio": union_area_ratio,
        "union_valid_area": int(union_valid_area),
        "total_valid_area": int(total_valid_area),
        "union_count": int(len(union_idx)),
        "patch_size": int(patch_size),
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
            "Hybrid v4+v6 Batch Pipeline: Use fixed patch size (v4), double-DBSCAN (v6), "
            "but strictly WITHOUT diameter constraint filtering. Evaluates ratio based on valid pixel area."
        )
    )
    # 输入输出对齐 v4
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--labels_csv", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260326)

    # 图像预处理参数对齐 v4
    parser.add_argument("--patch_size", type=int, default=8)
    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    
    # 聚类参数对齐 v6 (剔除 diameter 参数)
    parser.add_argument("--dbscan_eps", type=float, default=0.008)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--chain_eps", type=float, default=0.007)
    parser.add_argument("--refined_min_cluster_size", type=int, default=2)
    parser.add_argument("--decision_threshold", type=float, default=0.60)
    
    args = parser.parse_args()

    image_paths = _collect_images(
        path=args.input,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    image_paths = [p for p in image_paths if p.suffix.lower() in IMG_SUFFIXES]
    if not image_paths:
        raise RuntimeError(f"No images found under {args.input}")

    label_map = _load_label_map(args.labels_csv, image_paths)
    
    rows: List[Dict] = []
    success_count = 0
    failure_count = 0

    for i, image_path in enumerate(image_paths, start=1):
        gt_label = label_map.get(image_path.name, "unknown")
        if gt_label == "unknown":
            continue

        row = run_single_image_hybrid(
            image_path=image_path,
            output_dir=args.output_dir,
            gt_label=gt_label,
            patch_size=args.patch_size,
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

    if rows:
        csv_keys = list(rows[0].keys())
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_keys)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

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
                f"gt_pure_pred_pure={metrics['confusion_matrix'].get('gt_pure_pred_pure',0)}",
                f"gt_pure_pred_mix={metrics['confusion_matrix'].get('gt_pure_pred_mix',0)}",
                f"gt_mix_pred_pure={metrics['confusion_matrix'].get('gt_mix_pred_pure',0)}",
                f"gt_mix_pred_mix={metrics['confusion_matrix'].get('gt_mix_pred_mix',0)}",
            ]
        ) + "\n",
        encoding="utf-8",
    )

    print("[Done]")
    print(f"  images={len(rows)}")
    print(f"  accuracy={metrics['accuracy']:.6f}")

if __name__ == "__main__":
    main()
