#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from feat_extract_v6_sw_norm import (
    IMG_SUFFIXES,
    _collect_images,
    _dbscan_labels,
    _largest_cluster_indices,
    _minmax_gamma,
    _read_image_lossless,
    _refine_dbscan_labels_by_chain_filter,
    _sliding_positions,
    extract_patch_features_sliding,
    process_single_image,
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


def _normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    disp = _minmax_gamma(img, gamma=gamma)
    return np.clip(disp, 0.0, 1.0).astype(np.float32)


def _draw_sliding_overlay_on_ax(
    ax,
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    selected_patch_ids: List[int],
    overlay_title: str,
) -> None:
    from matplotlib.patches import Rectangle

    h, w = img.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)
    grid_h = int(ys.size)
    grid_w = int(xs.size)

    y_edges = sorted({int(y) for y in ys.tolist()} | {int(y + win_h) for y in ys.tolist()})
    x_edges = sorted({int(x) for x in xs.tolist()} | {int(x + win_w) for x in xs.tolist()})

    ax.imshow(img)
    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    for pid in selected_patch_ids:
        gy = pid // grid_w
        gx = pid % grid_w
        if gy < 0 or gy >= grid_h or gx < 0 or gx >= grid_w:
            continue
        y0 = int(ys[gy])
        x0 = int(xs[gx])
        y1 = y0 + win_h
        x1 = x0 + win_w
        rect = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            linewidth=0.0,
            edgecolor="none",
            facecolor="#d62828",
            alpha=0.28,
        )
        ax.add_patch(rect)

    ax.set_title(overlay_title)
    ax.set_axis_off()


def _label_to_color(labels: np.ndarray, cmap_name: str = "tab20") -> np.ndarray:
    import matplotlib.pyplot as plt

    if labels.size == 0:
        return np.zeros((0, 4), dtype=np.float64)

    cmap = plt.get_cmap(cmap_name)
    colors = np.zeros((labels.size, 4), dtype=np.float64)
    unique = np.unique(labels[labels >= 0])
    for idx, lab in enumerate(unique.tolist()):
        colors[labels == lab] = cmap(idx % cmap.N)
    colors[labels < 0] = (0.65, 0.65, 0.65, 0.65)
    return colors


def _plot_cluster_scatter(
    mean_points: np.ndarray,
    median_points: np.ndarray,
    labels_mean: np.ndarray,
    labels_median: np.ndarray,
    union_idx: List[int],
    out_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9.2, 4.4), dpi=180)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    colors_mean = _label_to_color(labels_mean)
    colors_median = _label_to_color(labels_median)

    ax1.scatter(mean_points[:, 0], mean_points[:, 1], s=10, c=colors_mean, linewidths=0.0)
    ax2.scatter(median_points[:, 0], median_points[:, 1], s=10, c=colors_median, linewidths=0.0)

    if union_idx:
        union_idx_arr = np.asarray(union_idx, dtype=int)
        ax1.scatter(
            mean_points[union_idx_arr, 0],
            mean_points[union_idx_arr, 1],
            s=26,
            facecolors="none",
            edgecolors="#000000",
            linewidths=0.6,
        )
        ax2.scatter(
            median_points[union_idx_arr, 0],
            median_points[union_idx_arr, 1],
            s=26,
            facecolors="none",
            edgecolors="#000000",
            linewidths=0.6,
        )

    for ax, subtitle in ((ax1, "mean rg"), (ax2, "median rg")):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("r / (r+g+b)")
        ax.set_ylabel("g / (r+g+b)")
        ax.set_title(subtitle)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_overlay_with_scatter(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    selected_patch_ids: List[int],
    mean_points: np.ndarray,
    median_points: np.ndarray,
    labels_mean: np.ndarray,
    labels_median: np.ndarray,
    union_idx: List[int],
    out_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.6, 7.6), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.25, 1.25])
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_overlay = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    ax_raw.imshow(img)
    ax_raw.set_title("raw (min-max, gamma=2.2)")
    ax_raw.set_axis_off()

    _draw_sliding_overlay_on_ax(
        ax=ax_overlay,
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        selected_patch_ids=selected_patch_ids,
        overlay_title="overlay",
    )

    colors_mean = _label_to_color(labels_mean)
    colors_median = _label_to_color(labels_median)

    ax1.scatter(mean_points[:, 0], mean_points[:, 1], s=10, c=colors_mean, linewidths=0.0)
    ax2.scatter(median_points[:, 0], median_points[:, 1], s=10, c=colors_median, linewidths=0.0)

    if union_idx:
        union_idx_arr = np.asarray(union_idx, dtype=int)
        ax1.scatter(
            mean_points[union_idx_arr, 0],
            mean_points[union_idx_arr, 1],
            s=26,
            facecolors="none",
            edgecolors="#000000",
            linewidths=0.6,
        )
        ax2.scatter(
            median_points[union_idx_arr, 0],
            median_points[union_idx_arr, 1],
            s=26,
            facecolors="none",
            edgecolors="#000000",
            linewidths=0.6,
        )

    for ax, subtitle in ((ax1, "mean rg"), (ax2, "median rg")):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("r / (r+g+b)")
        ax.set_ylabel("g / (r+g+b)")
        ax.set_title(subtitle)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _union_patch_ids(
    labels_mean: np.ndarray,
    labels_median: np.ndarray,
) -> List[int]:
    idx_mean = _largest_cluster_indices(labels_mean)
    idx_median = _largest_cluster_indices(labels_median)
    return sorted(set(idx_mean.tolist()) & set(idx_median.tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate feat_extract_v6_sw and export failure cases into separate folders. "
            "Decision rule: largest_union_cluster_area_ratio >= threshold => pure, else mix."
        )
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
        help="Directory containing test images.",
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test_input/labels.csv"),
        help="CSV with filename/class_name or filename/label.",
    )
    parser.add_argument(
        "--assume_all_mix",
        action="store_true",
        help="Assume all images are mix (skip labels CSV).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_sw_norm"
        ),
        help="Output directory for failure case folders.",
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

    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)

    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)

    parser.add_argument("--dbscan_eps", type=float, default=0.005)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--chain_eps", type=float, default=0.0045)
    parser.add_argument("--refined_min_cluster_size", type=int, default=2)
    parser.add_argument("--component_max_diameter", type=float, default=0.0)

    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"--input_dir not found: {args.input_dir}")
    if not (0.0 <= args.decision_threshold <= 1.0):
        raise ValueError("--decision_threshold must be in [0, 1]")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h/--win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h/--stride_w must be > 0")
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

    if args.assume_all_mix:
        label_map = {p.name: "mix" for p in image_paths}
    else:
        label_map = _load_label_map(args.labels_csv, image_paths)
        missing_labels = [p.name for p in image_paths if p.name not in label_map]
        if missing_labels:
            raise RuntimeError(
                f"Missing labels for {len(missing_labels)} images. "
                f"Examples: {missing_labels[:10]}"
            )

    out_dir = args.output_dir
    gt_mix_pred_pure_dir = out_dir / "failurecase_gt_mix_pred_pure"
    gt_pure_pred_mix_dir = out_dir / "failurecase_gt_pure_pred_mix"
    gt_mix_pred_pure_dir.mkdir(parents=True, exist_ok=True)
    gt_pure_pred_mix_dir.mkdir(parents=True, exist_ok=True)

    count_total = 0
    count_fail = 0
    count_gt_mix_pred_pure = 0
    count_gt_pure_pred_mix = 0

    for i, p in enumerate(image_paths, start=1):
        gt = label_map[p.name]

        feat = process_single_image(
            image_path=p,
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
            component_max_diameter=args.component_max_diameter,
        )
        ratio = float(feat["largest_union_cluster_area_ratio"])
        pred = "pure" if ratio >= args.decision_threshold else "mix"

        count_total += 1
        if pred != gt:
            count_fail += 1
            if gt == "mix" and pred == "pure":
                shutil.copy2(p, gt_mix_pred_pure_dir / p.name)
                count_gt_mix_pred_pure += 1
                vis_dir = gt_mix_pred_pure_dir
            elif gt == "pure" and pred == "mix":
                shutil.copy2(p, gt_pure_pred_mix_dir / p.name)
                count_gt_pure_pred_mix += 1
                vis_dir = gt_pure_pred_mix_dir
            else:
                vis_dir = out_dir

            raw_img = _read_image_lossless(p)
            img = _minmax_gamma(raw_img, gamma=2.2)
            disp_img = _normalize_for_display(raw_img, gamma=2.2)
            patch_feats, grid_shape = extract_patch_features_sliding(
                img=img,
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                brightness_low_percentile=args.brightness_low_percentile,
                brightness_high_percentile=args.brightness_high_percentile,
                min_valid_ratio=args.min_valid_ratio,
                min_valid_pixels=args.min_valid_pixels,
            )

            mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
            median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)

            labels_mean_raw = _dbscan_labels(
                mean_points,
                eps=args.dbscan_eps,
                min_samples=args.dbscan_min_samples,
            )
            labels_median_raw = _dbscan_labels(
                median_points,
                eps=args.dbscan_eps,
                min_samples=args.dbscan_min_samples,
            )
            labels_mean, _ = _refine_dbscan_labels_by_chain_filter(
                points=mean_points,
                dbscan_labels=labels_mean_raw,
                chain_eps=args.chain_eps,
                refined_min_cluster_size=args.refined_min_cluster_size,
                component_max_diameter=args.component_max_diameter,
            )
            labels_median, _ = _refine_dbscan_labels_by_chain_filter(
                points=median_points,
                dbscan_labels=labels_median_raw,
                chain_eps=args.chain_eps,
                refined_min_cluster_size=args.refined_min_cluster_size,
                component_max_diameter=args.component_max_diameter,
            )

            union_idx_final = _union_patch_ids(labels_mean, labels_median)

            combo_path = vis_dir / f"{p.stem}_combo.png"
            title = f"gt={gt}, pred={pred}, ratio={ratio:.4f}"

            _plot_overlay_with_scatter(
                img=disp_img,
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                selected_patch_ids=union_idx_final,
                mean_points=mean_points,
                median_points=median_points,
                labels_mean=labels_mean,
                labels_median=labels_median,
                union_idx=union_idx_final,
                out_path=combo_path,
                title=title,
            )

        if i % 100 == 0 or i == len(image_paths):
            print(f"processed {i}/{len(image_paths)}")

    print("[Done]")
    print(f"  total={count_total}")
    print(f"  failure={count_fail}")
    print(f"  gt_mix_pred_pure={count_gt_mix_pred_pure}")
    print(f"  gt_pure_pred_mix={count_gt_pure_pred_mix}")
    print(f"  output_dir={out_dir}")


if __name__ == "__main__":
    main()
