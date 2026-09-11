#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from feat_extract_v6_sw import IMG_SUFFIXES, _collect_images, process_single_image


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

    ratio_vals = np.asarray([r["largest_union_cluster_area_ratio"] for r in rows], dtype=np.float64)
    mix_ratio_vals = np.asarray(
        [r["largest_union_cluster_area_ratio"] for r in mix_rows], dtype=np.float64
    )
    pure_ratio_vals = np.asarray(
        [r["largest_union_cluster_area_ratio"] for r in pure_rows], dtype=np.float64
    )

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
        "largest_union_cluster_area_ratio_stats": {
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
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "grid_h",
        "grid_w",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "dbscan_eps",
        "dbscan_min_samples",
        "chain_eps",
        "refined_min_cluster_size",
        "component_max_diameter",
        "total_patch_count",
        "raw_largest_count_mean",
        "raw_largest_count_median",
        "refined_cluster_count_mean",
        "refined_cluster_count_median",
        "largest_count_mean",
        "largest_count_median",
        "union_count",
        "union_area_ratio",
        "largest_union_cluster_area_ratio",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def _write_summary_txt(summary: Dict, out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    cm = summary["confusion_matrix"]
    lines = [
        "[ModuleV6 SW Eval Summary]",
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


def _plot_ratio_histogram(
    ratios: np.ndarray,
    out_path: Path,
    bins: int = 40,
    title: str = "Largest Union Cluster Area Ratio Histogram",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.5, 4.8), dpi=180)
    ax = fig.add_subplot(1, 1, 1)

    hist_bins = np.linspace(0.0, 1.0, max(2, bins) + 1)
    ax.hist(ratios, bins=hist_bins, color="#355070", alpha=0.9, edgecolor="white")
    ax.axvline(float(np.mean(ratios)), color="#d62828", linestyle="--", linewidth=1.6, label="mean")
    ax.axvline(float(np.percentile(ratios, 50)), color="#2a9d8f", linestyle="--", linewidth=1.6, label="p50")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("largest_union_cluster_area_ratio")
    ax.set_ylabel("image count")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate feat_extract_v6_sw on labeled test set. "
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
        "--output_dir",
        type=Path,
        default=Path(
            "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_sw/param2/eval-result"
        ),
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

    parser.add_argument("--win_h", type=int, default=8)
    parser.add_argument("--win_w", type=int, default=8)
    parser.add_argument("--stride_h", type=int, default=4)
    parser.add_argument("--stride_w", type=int, default=4)

    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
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

    label_map = _load_label_map(args.labels_csv, image_paths)
    missing_labels = [p.name for p in image_paths if p.name not in label_map]
    if missing_labels:
        raise RuntimeError(
            f"Missing labels for {len(missing_labels)} images. "
            f"Examples: {missing_labels[:10]}"
        )

    rows: List[Dict] = []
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

        row = {
            **feat,
            "gt_label": gt,
            "pred_label": pred,
            "is_correct": int(pred == gt),
            "decision_threshold": float(args.decision_threshold),
        }
        rows.append(row)

        if i % 100 == 0 or i == len(image_paths):
            print(f"processed {i}/{len(image_paths)}")

    summary = _metrics_from_rows(rows)
    summary["decision_threshold"] = float(args.decision_threshold)
    summary["input_dir"] = str(args.input_dir)
    summary["labels_csv"] = str(args.labels_csv)
    summary["params"] = {
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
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
    per_image_csv = args.output_dir / "moduleV6_sw_eval_per_image.csv"
    summary_json = args.output_dir / "moduleV6_sw_eval_summary.json"
    summary_txt = args.output_dir / "moduleV6_sw_eval_summary.txt"

    _write_rows_csv(rows, per_image_csv)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    _write_summary_txt(summary, summary_txt)

    ratio_vals = np.asarray([r["largest_union_cluster_area_ratio"] for r in rows], dtype=np.float64)
    mix_vals = np.asarray(
        [r["largest_union_cluster_area_ratio"] for r in rows if r["gt_label"] == "mix"],
        dtype=np.float64,
    )
    pure_vals = np.asarray(
        [r["largest_union_cluster_area_ratio"] for r in rows if r["gt_label"] == "pure"],
        dtype=np.float64,
    )

    _plot_ratio_histogram(
        ratios=ratio_vals,
        out_path=args.output_dir / "hist_all.png",
        bins=40,
        title="Dataset Histogram: Largest Union Cluster Area Ratio",
    )
    if mix_vals.size:
        _plot_ratio_histogram(
            ratios=mix_vals,
            out_path=args.output_dir / "hist_mix.png",
            bins=40,
            title="Mix Histogram: Largest Union Cluster Area Ratio",
        )
    if pure_vals.size:
        _plot_ratio_histogram(
            ratios=pure_vals,
            out_path=args.output_dir / "hist_pure.png",
            bins=40,
            title="Pure Histogram: Largest Union Cluster Area Ratio",
        )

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
