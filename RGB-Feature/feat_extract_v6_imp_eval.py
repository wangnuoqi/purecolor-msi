#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from feat_extract_v6_imp import (
    IMG_SUFFIXES,
    _collect_images,
    _connected_components_from_adjacency,
    _dbscan_labels,
    _read_image_lossless,
    extract_patch_features,
)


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
                fn = row.get("filename", "").strip()
                if not fn or fn not in name_set:
                    continue
                cls_name = _normalize_label(row.get("class_name", ""))
                if cls_name is None:
                    cls_name = _normalize_label(row.get("label", ""))
                if cls_name is not None:
                    label_map[fn] = cls_name

    for p in image_paths:
        if p.name in label_map:
            continue
        infer = _infer_label_from_name(p.name)
        if infer is not None:
            label_map[p.name] = infer

    return label_map


def _safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def _metrics_from_rows(rows: List[Dict]) -> Dict:
    total = len(rows)
    correct = sum(int(r["is_correct"]) for r in rows)

    mix_rows = [r for r in rows if r["gt_label"] == "mix"]
    pure_rows = [r for r in rows if r["gt_label"] == "pure"]
    mix_correct = sum(int(r["is_correct"]) for r in mix_rows)
    pure_correct = sum(int(r["is_correct"]) for r in pure_rows)

    tp_mix = sum(int(r["gt_label"] == "mix" and r["pred_label"] == "mix") for r in rows)
    tn_mix = sum(int(r["gt_label"] == "pure" and r["pred_label"] == "pure") for r in rows)
    fp_mix = sum(int(r["gt_label"] == "pure" and r["pred_label"] == "mix") for r in rows)
    fn_mix = sum(int(r["gt_label"] == "mix" and r["pred_label"] == "pure") for r in rows)

    ratio_vals = np.asarray([r["union_area_ratio"] for r in rows], dtype=np.float64)
    mix_ratio_vals = np.asarray([r["union_area_ratio"] for r in mix_rows], dtype=np.float64)
    pure_ratio_vals = np.asarray([r["union_area_ratio"] for r in pure_rows], dtype=np.float64)

    return {
        "count_all": int(total),
        "count_mix": int(len(mix_rows)),
        "count_pure": int(len(pure_rows)),
        "accuracy_all": _safe_div(correct, total),
        "accuracy_mix": _safe_div(mix_correct, len(mix_rows)),
        "accuracy_pure": _safe_div(pure_correct, len(pure_rows)),
        "mix_precision": _safe_div(tp_mix, tp_mix + fp_mix),
        "mix_recall": _safe_div(tp_mix, tp_mix + fn_mix),
        "mix_f1": _safe_div(2 * tp_mix, 2 * tp_mix + fp_mix + fn_mix),
        "confusion_matrix": {
            "gt_mix_pred_mix": int(tp_mix),
            "gt_mix_pred_pure": int(fn_mix),
            "gt_pure_pred_mix": int(fp_mix),
            "gt_pure_pred_pure": int(tn_mix),
        },
        "union_area_ratio_stats": {
            "all_mean": float(np.mean(ratio_vals)) if ratio_vals.size else 0.0,
            "all_p50": float(np.percentile(ratio_vals, 50)) if ratio_vals.size else 0.0,
            "all_p95": float(np.percentile(ratio_vals, 95)) if ratio_vals.size else 0.0,
            "mix_mean": float(np.mean(mix_ratio_vals)) if mix_ratio_vals.size else 0.0,
            "mix_p50": float(np.percentile(mix_ratio_vals, 50)) if mix_ratio_vals.size else 0.0,
            "pure_mean": float(np.mean(pure_ratio_vals)) if pure_ratio_vals.size else 0.0,
            "pure_p50": float(np.percentile(pure_ratio_vals, 50)) if pure_ratio_vals.size else 0.0,
        },
    }


def _write_rows_csv(rows: List[Dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "image_name",
        "image_path",
        "gt_label",
        "pred_label",
        "is_correct",
        "decision_threshold",
        "largest_union_cluster_area_ratio",
        "union_area_ratio",
        "union_count",
        "raw_largest_count_mean",
        "raw_largest_count_median",
        "refined_cluster_count_mean",
        "refined_cluster_count_median",
        "largest_count_mean",
        "largest_count_median",
        "total_patch_count",
        "dbscan_eps",
        "dbscan_min_samples",
        "chain_eps",
        "refined_min_cluster_size",
        "component_max_diameter",
        "grid_size",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def _largest_cluster_indices_by_area(labels: np.ndarray, patch_areas: np.ndarray) -> np.ndarray:
    cluster_ids = np.unique(labels[labels >= 0])
    if cluster_ids.size == 0:
        return np.empty((0,), dtype=int)

    best_idx = np.empty((0,), dtype=int)
    best_area = -1
    for cid in cluster_ids.tolist():
        idx = np.where(labels == cid)[0]
        area = int(patch_areas[idx].sum())
        if area > best_area:
            best_area = area
            best_idx = idx
    return best_idx


def _drop_farthest_points_until_diameter_ok(
    points: np.ndarray,
    min_cluster_size: int,
    max_diameter: float,
) -> np.ndarray:
    active = np.ones(points.shape[0], dtype=bool)
    if max_diameter <= 0.0:
        return np.where(active)[0]

    while True:
        active_idx = np.where(active)[0]
        if active_idx.size == 0:
            return active_idx
        if active_idx.size < min_cluster_size:
            return np.empty((0,), dtype=int)

        active_points = points[active_idx]
        dmat = np.linalg.norm(active_points[:, None, :] - active_points[None, :, :], axis=2)
        farthest_flat = int(np.argmax(dmat))
        i_local, j_local = np.unravel_index(farthest_flat, dmat.shape)
        max_dist = float(dmat[i_local, j_local])
        if max_dist <= max_diameter:
            return active_idx

        if active_idx.size - 2 < min_cluster_size:
            return np.empty((0,), dtype=int)

        active[active_idx[i_local]] = False
        active[active_idx[j_local]] = False


def _refine_only_largest_raw_cluster(
    points: np.ndarray,
    patch_areas: np.ndarray,
    dbscan_eps: float,
    dbscan_min_samples: int,
    chain_eps: float,
    refined_min_cluster_size: int,
    component_max_diameter: float,
) -> tuple[np.ndarray, np.ndarray]:
    raw_labels = _dbscan_labels(points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    refined_labels = np.full(points.shape[0], -1, dtype=int)

    raw_largest_idx = _largest_cluster_indices_by_area(raw_labels, patch_areas)
    if raw_largest_idx.size == 0:
        return raw_labels, refined_labels

    raw_largest_points = points[raw_largest_idx]
    dmat = np.linalg.norm(
        raw_largest_points[:, None, :] - raw_largest_points[None, :, :],
        axis=2,
    )
    adjacency = dmat <= chain_eps
    components = _connected_components_from_adjacency(adjacency)

    next_label = 0
    for comp_local in components:
        comp_idx = raw_largest_idx[comp_local]
        if comp_idx.size < refined_min_cluster_size:
            continue

        keep_local = np.arange(comp_idx.size, dtype=int)
        if component_max_diameter > 0.0:
            keep_local = _drop_farthest_points_until_diameter_ok(
                points=points[comp_idx],
                min_cluster_size=refined_min_cluster_size,
                max_diameter=component_max_diameter,
            )

        if keep_local.size < refined_min_cluster_size:
            continue

        keep_idx = comp_idx[keep_local]
        refined_labels[keep_idx] = next_label
        next_label += 1

    return raw_labels, refined_labels


def _largest_connected_area_on_grid(
    selected_patch_ids: Sequence[int],
    patch_areas: np.ndarray,
    grid_size: int,
) -> int:
    if not selected_patch_ids:
        return 0

    mask = np.zeros((grid_size, grid_size), dtype=bool)
    for pid in selected_patch_ids:
        gy = pid // grid_size
        gx = pid % grid_size
        mask[gy, gx] = True

    visited = np.zeros_like(mask, dtype=bool)
    best_area = 0

    for y in range(grid_size):
        for x in range(grid_size):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            area = 0
            while stack:
                cy, cx = stack.pop()
                pid = cy * grid_size + cx
                area += int(patch_areas[pid])

                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < grid_size and 0 <= nx < grid_size and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            best_area = max(best_area, area)

    return best_area


def process_single_image(
    image_path: Path,
    grid_size: int = 30,
    brightness_low_percentile: float = 5.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
    dbscan_eps: float = 0.005,
    dbscan_min_samples: int = 2,
    chain_eps: float = 0.0015,
    refined_min_cluster_size: int = 2,
    component_max_diameter: float = 0.05,
) -> Dict:
    img = _read_image_lossless(image_path)
    patch_feats = extract_patch_features(
        img=img,
        grid_size=grid_size,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )

    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)
    patch_areas = np.asarray([x.area for x in patch_feats], dtype=np.int64)

    labels_mean_raw, labels_mean = _refine_only_largest_raw_cluster(
        points=mean_points,
        patch_areas=patch_areas,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
    )
    labels_median_raw, labels_median = _refine_only_largest_raw_cluster(
        points=median_points,
        patch_areas=patch_areas,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        chain_eps=chain_eps,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
    )

    idx_mean_raw = _largest_cluster_indices_by_area(labels_mean_raw, patch_areas)
    idx_median_raw = _largest_cluster_indices_by_area(labels_median_raw, patch_areas)
    idx_mean = _largest_cluster_indices_by_area(labels_mean, patch_areas)
    idx_median = _largest_cluster_indices_by_area(labels_median, patch_areas)
    n_mean_refined = int(np.unique(labels_mean[labels_mean >= 0]).size)
    n_median_refined = int(np.unique(labels_median[labels_median >= 0]).size)

    union_idx = sorted(set(idx_mean.tolist()) & set(idx_median.tolist()))
    total_area = int(patch_areas.sum())
    union_area = int(patch_areas[np.asarray(union_idx, dtype=int)].sum()) if union_idx else 0
    largest_union_cc_area = _largest_connected_area_on_grid(
        selected_patch_ids=union_idx,
        patch_areas=patch_areas,
        grid_size=grid_size,
    )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "grid_size": int(grid_size),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "chain_eps": float(chain_eps),
        "refined_min_cluster_size": int(refined_min_cluster_size),
        "component_max_diameter": float(component_max_diameter),
        "total_patch_count": int(len(patch_feats)),
        "raw_largest_count_mean": int(idx_mean_raw.size),
        "raw_largest_count_median": int(idx_median_raw.size),
        "refined_cluster_count_mean": int(n_mean_refined),
        "refined_cluster_count_median": int(n_median_refined),
        "largest_count_mean": int(idx_mean.size),
        "largest_count_median": int(idx_median.size),
        "union_count": int(len(union_idx)),
        "union_area_ratio": float(union_area / max(total_area, 1)),
        "largest_union_cluster_area_ratio": float(largest_union_cc_area / max(total_area, 1)),
    }


def _write_summary_txt(summary: Dict, out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    cm = summary["confusion_matrix"]
    lines = [
        "[ModuleV6 Imp Eval Summary]",
        f"decision_metric={summary['decision_metric']}",
        f"count_all={summary['count_all']}",
        f"count_mix={summary['count_mix']}",
        f"count_pure={summary['count_pure']}",
        f"accuracy_all={summary['accuracy_all']:.6f}",
        f"accuracy_mix={summary['accuracy_mix']:.6f}",
        f"accuracy_pure={summary['accuracy_pure']:.6f}",
        f"mix_precision={summary['mix_precision']:.6f}",
        f"mix_recall={summary['mix_recall']:.6f}",
        f"mix_f1={summary['mix_f1']:.6f}",
        "[Confusion Matrix]",
        f"gt_mix_pred_mix={cm['gt_mix_pred_mix']}",
        f"gt_mix_pred_pure={cm['gt_mix_pred_pure']}",
        f"gt_pure_pred_mix={cm['gt_pure_pred_mix']}",
        f"gt_pure_pred_pure={cm['gt_pure_pred_pure']}",
    ]
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate feat_extract_v6_imp on labeled test set. "
            "Decision rule: union_area_ratio >= threshold => pure, else mix."
        )
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test_input"),
        help="Directory containing test images.",
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test_input/labels.csv"),
        help="CSV with filename/class_name or filename/label.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp"),
        help="Output directory for eval reports.",
    )
    parser.add_argument(
        "--decision_threshold",
        type=float,
        default=0.60,
        help="Ratio threshold: < threshold => mix, >= threshold => pure.",
    )

    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260326)

    # Keep defaults aligned with feat_extract_v6_imp.py CLI defaults.
    parser.add_argument("--grid_size", type=int, default=30)
    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument("--dbscan_eps", type=float, default=0.005)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument(
        "--chain_eps",
        type=float,
        default=0.0015,
        help="Intra-cluster edge threshold for chain filtering (usually <= dbscan_eps).",
    )
    parser.add_argument("--refined_min_cluster_size", type=int, default=2)
    parser.add_argument("--component_max_diameter", type=float, default=0.05)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"--input_dir not found: {args.input_dir}")
    if not (0.0 <= args.decision_threshold <= 1.0):
        raise ValueError("--decision_threshold must be in [0, 1]")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if args.grid_size <= 0:
        raise ValueError("--grid_size must be > 0")
    if args.dbscan_eps <= 0:
        raise ValueError("--dbscan_eps must be > 0")
    if args.dbscan_min_samples <= 0:
        raise ValueError("--dbscan_min_samples must be > 0")
    if args.chain_eps <= 0:
        raise ValueError("--chain_eps must be > 0")
    if args.refined_min_cluster_size <= 0:
        raise ValueError("--refined_min_cluster_size must be > 0")
    if args.component_max_diameter < 0:
        raise ValueError("--component_max_diameter must be >= 0")
    if args.chain_eps > args.dbscan_eps:
        print("[Warn] --chain_eps > --dbscan_eps, chain filtering will be very weak.")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")

    image_paths = _collect_images(
        path=args.input_dir,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
    )
    image_paths = [p for p in image_paths if p.suffix.lower() in IMG_SUFFIXES]
    if not image_paths:
        raise RuntimeError(f"No images found in {args.input_dir}")

    label_map = _load_label_map(args.labels_csv, image_paths)
    missing_labels = [p.name for p in image_paths if p.name not in label_map]
    if missing_labels:
        raise RuntimeError(
            f"Missing labels for {len(missing_labels)} images. "
            f"Examples: {missing_labels[:10]}"
        )

    rows: List[Dict] = []
    for i, image_path in enumerate(image_paths, start=1):
        gt = label_map[image_path.name]

        feat = process_single_image(
            image_path=image_path,
            grid_size=args.grid_size,
            brightness_low_percentile=args.brightness_low_percentile,
            brightness_high_percentile=args.brightness_high_percentile,
            min_valid_ratio=args.min_valid_ratio,
            min_valid_pixels=args.min_valid_pixels,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            chain_eps=args.chain_eps,
            refined_min_cluster_size=args.refined_min_cluster_size,
            component_max_diameter=args.component_max_diameter,
        )
        ratio = float(feat["union_area_ratio"])
        pred = "pure" if ratio >= args.decision_threshold else "mix"

        rows.append(
            {
                **feat,
                "gt_label": gt,
                "pred_label": pred,
                "is_correct": int(pred == gt),
                "decision_threshold": float(args.decision_threshold),
            }
        )

        if i % 100 == 0 or i == len(image_paths):
            print(f"processed {i}/{len(image_paths)}")

    summary = _metrics_from_rows(rows)
    summary["decision_threshold"] = float(args.decision_threshold)
    summary["decision_metric"] = "union_area_ratio"
    summary["input_dir"] = str(args.input_dir)
    summary["labels_csv"] = str(args.labels_csv)
    summary["params"] = {
        "grid_size": int(args.grid_size),
        "brightness_low_percentile": float(args.brightness_low_percentile),
        "brightness_high_percentile": float(args.brightness_high_percentile),
        "min_valid_ratio": float(args.min_valid_ratio),
        "min_valid_pixels": int(args.min_valid_pixels),
        "dbscan_eps": float(args.dbscan_eps),
        "dbscan_min_samples": int(args.dbscan_min_samples),
        "chain_eps": float(args.chain_eps),
        "refined_min_cluster_size": int(args.refined_min_cluster_size),
        "component_max_diameter": float(args.component_max_diameter),
        "max_images": int(args.max_images),
        "random_sample": int(args.random_sample),
        "sample_seed": int(args.sample_seed),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image_csv = args.output_dir / "moduleV6_imp_eval_per_image.csv"
    summary_json = args.output_dir / "moduleV6_imp_eval_summary.json"
    summary_txt = args.output_dir / "moduleV6_imp_eval_summary.txt"

    _write_rows_csv(rows, per_image_csv)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    _write_summary_txt(summary, summary_txt)

    print("[Done]")
    print(f"  threshold={args.decision_threshold:.3f}")
    print(f"  accuracy_all={summary['accuracy_all']:.6f}")
    print(f"  accuracy_mix={summary['accuracy_mix']:.6f}")
    print(f"  accuracy_pure={summary['accuracy_pure']:.6f}")
    print(f"  per_image_csv={per_image_csv}")
    print(f"  summary_json={summary_json}")
    print(f"  summary_txt={summary_txt}")


if __name__ == "__main__":
    main()
