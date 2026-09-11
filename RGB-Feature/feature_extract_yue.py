#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 从 pure color 数据集中提取色度特征，并统计指定指标分布（直方图）
import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


def _read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] >= 4:
        img = img[..., :3]
    return img


def _chromaticity_from_rgb(rgb: np.ndarray) -> np.ndarray:
    s = np.sum(rgb, axis=-1, keepdims=True)
    # Avoid divide-by-zero; for zero-sum pixels, set chroma to 0.
    s_safe = np.where(s == 0, 1.0, s)
    rg = rgb[..., :2] / s_safe
    rg = np.where(s == 0, 0.0, rg)
    return rg


def extract_four_features(
    img: np.ndarray,
    g_low_ratio: float = 0.05,
    g_high_ratio: float = 0.95,
) -> np.ndarray:
    img_f = img.astype(np.float64, copy=False)

    if np.issubdtype(img.dtype, np.integer):
        g_max_value = float(np.iinfo(img.dtype).max)
    elif np.issubdtype(img.dtype, np.floating):
        g_max_value = 1.0 if float(np.nanmax(img_f[..., 1])) <= 1.5 else float(np.nanmax(img_f[..., 1]))
    else:  # pragma: no cover
        g_max_value = float(np.nanmax(img_f[..., 1]))

    g_low = g_low_ratio * g_max_value
    g_high = g_high_ratio * g_max_value
    g_channel = img_f[..., 1]
    mask = (g_channel >= g_low) & (g_channel <= g_high)
    if not np.any(mask):
        mask = np.ones(g_channel.shape, dtype=bool)

    sel = img_f[mask]
    r = sel[:, 0]
    g = sel[:, 1]
    b = sel[:, 2]

    # 1) max chromaticities (per-channel max, then normalize)
    rgb_max = np.array([r.max(), g.max(), b.max()], dtype=np.float64)
    rg_max = _chromaticity_from_rgb(rgb_max)

    # 2) mean chromaticities (per-channel mean, then normalize)
    rgb_mean = np.array([r.mean(), g.mean(), b.mean()], dtype=np.float64)
    rg_mean = _chromaticity_from_rgb(rgb_mean)

    # 3) brightest pixel chromaticities (max R+G+B)
    intensity = r + g + b
    flat_idx_bright = int(np.argmax(intensity))
    rgb_bright = sel[flat_idx_bright]
    rg_bright = _chromaticity_from_rgb(rgb_bright)

    # 4) darkest pixel chromaticities (min R+G+B)
    flat_idx_dark = int(np.argmin(intensity))
    rgb_dark = sel[flat_idx_dark]
    rg_dark = _chromaticity_from_rgb(rgb_dark)

    points = np.stack([rg_max, rg_mean, rg_bright, rg_dark], axis=0)
    return points.astype(np.float64)


def compute_compactness(points_rg: np.ndarray) -> dict:
    centroid = points_rg.mean(axis=0)
    # Pairwise distances among the four points
    dists = []
    for i in range(points_rg.shape[0]):
        for j in range(i + 1, points_rg.shape[0]):
            dists.append(np.linalg.norm(points_rg[i] - points_rg[j]))
    max_pairwise = float(np.max(dists)) if dists else 0.0
    min_pairwise = float(np.min(dists)) if dists else 0.0
    mean_pairwise = float(np.mean(dists)) if dists else 0.0
    return {
        "centroid_r": float(centroid[0]),
        "centroid_g": float(centroid[1]),
        "max_pairwise_dist": max_pairwise,
        "min_pairwise_dist": min_pairwise,
        "mean_pairwise_dist": mean_pairwise,
    }


def plot_metric_histogram(
    values: np.ndarray,
    metric_name: str,
    out_path: Path,
    bins: int = 50,
    bin_width: float = 0.01,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        raise RuntimeError("matplotlib is required for histogram visualization") from e

    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        raise ValueError("values must be non-empty")

    def _safe_bin_width(xmax: float, default_div: int) -> float:
        if xmax <= 0:
            return 1.0 / max(default_div, 1)
        return xmax / max(default_div, 1)

    def _make_edges(vmin: float, vmax: float, width: float, fallback_bins: int) -> np.ndarray:
        if vmax <= vmin:
            return np.array([vmin, vmin + 1e-6], dtype=np.float64)
        if width > 0:
            n = int(np.ceil((vmax - vmin) / width))
            n = max(1, n)
            edges = vmin + np.arange(n + 1, dtype=np.float64) * width
            if edges[-1] < vmax:
                edges = np.append(edges, vmax)
            return edges
        return np.linspace(vmin, vmax, max(2, fallback_bins + 1), dtype=np.float64)

    vmin = float(vals.min())
    vmax = float(vals.max())
    full_w = bin_width if bin_width > 0 else _safe_bin_width(vmax - vmin, default_div=max(20, bins))
    p95 = float(np.percentile(vals, 95))

    full_edges = _make_edges(vmin, vmax, full_w, bins)

    fig = plt.figure(figsize=(7.5, 4.8), dpi=170)
    ax1 = fig.add_subplot(1, 1, 1)
    ax1.hist(
        vals,
        bins=full_edges,
        color="#457b9d",
        edgecolor="black",
        linewidth=0.4,
        alpha=0.9,
    )
    ax1.axvline(p95, color="#d62828", linestyle="--", linewidth=1.4, label=f"p95={p95:.4f}")
    ax1.set_title(f"{metric_name} | full range | bin_w={full_w:.6g}", fontsize=9)
    ax1.set_xlabel(metric_name)
    ax1.set_ylabel("count")
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax1.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract chromaticity metric per image and visualize its dataset histogram."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/pure-color/pc-filtered"),
        help="Directory with PNG images.",
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/4feature_stats.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/4feature_summary_filtered.json"),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--vis_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis"),
        help="Directory to save visualization files.",
    )
    parser.add_argument(
        "--vis_n",
        type=int,
        default=0,
        help="Number of random images to visualize as chromaticity scatters. 0 disables.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for visualization sampling.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="max_pairwise_dist",
        choices=["min_pairwise_dist", "max_pairwise_dist", "mean_pairwise_dist"],
        help="指定要统计的指标名称。",
    )
    parser.add_argument(
        "--hist_path",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/max_pairwise_hist.png"),
        help="直方图输出路径。",
    )
    parser.add_argument(
        "--hist_bins",
        type=int,
        default=50,
        help="直方图 bins 数量。",
    )
    parser.add_argument(
        "--hist_bin_width",
        type=float,
        default=0.01,
        help="直方图固定 bin 宽度，默认 0.01。",
    )
    parser.add_argument(
        "--g_low_ratio",
        type=float,
        default=0.05,
        help="G 通道掩码下界比例（相对于 Gmax），默认 0.05。",
    )
    parser.add_argument(
        "--g_high_ratio",
        type=float,
        default=0.95,
        help="G 通道掩码上界比例（相对于 Gmax），默认 0.95。",
    )
    args = parser.parse_args()

    if not (0.0 <= args.g_low_ratio <= 1.0):
        raise ValueError("--g_low_ratio must be in [0, 1]")
    if not (0.0 <= args.g_high_ratio <= 1.0):
        raise ValueError("--g_high_ratio must be in [0, 1]")
    if args.g_low_ratio > args.g_high_ratio:
        raise ValueError("--g_low_ratio cannot be greater than --g_high_ratio")
    if args.hist_bins <= 0:
        raise ValueError("--hist_bins must be > 0")
    if args.hist_bin_width <= 0:
        raise ValueError("--hist_bin_width must be > 0")

    input_dir = args.input
    if not input_dir.exists():
        raise FileNotFoundError(str(input_dir))

    png_paths = sorted(input_dir.rglob("*.png"))
    if not png_paths:
        raise RuntimeError(f"No PNG files found in {input_dir}")

    rows = []
    metric_list = []
    metric_best = None
    metric_path = None
    p95_target = None
    p95_best = None
    p95_path = None

    for p in png_paths:
        img = _read_image_lossless(p)
        points = extract_four_features(
            img,
            g_low_ratio=args.g_low_ratio,
            g_high_ratio=args.g_high_ratio,
        )  # shape (4,2)
        compact = compute_compactness(points)
        metric_value = float(compact[args.metric])
        metric_list.append(metric_value)
        if metric_best is None or metric_value > metric_best:
            metric_best = metric_value
            metric_path = p

        row = {
            "path": str(p),
            "r_max": points[0, 0],
            "g_max": points[0, 1],
            "r_mean": points[1, 0],
            "g_mean": points[1, 1],
            "r_bright": points[2, 0],
            "g_bright": points[2, 1],
            "r_dark": points[3, 0],
            "g_dark": points[3, 1],
            "centroid_r": compact["centroid_r"],
            "centroid_g": compact["centroid_g"],
            "max_pairwise_dist": compact["max_pairwise_dist"],
            "min_pairwise_dist": compact["min_pairwise_dist"],
            "mean_pairwise_dist": compact["mean_pairwise_dist"],
        }
        rows.append(row)

    metric_arr = np.array(metric_list, dtype=np.float64)
    summary = {
        "count": int(metric_arr.size),
        "metric": args.metric,
        "g_low_ratio": float(args.g_low_ratio),
        "g_high_ratio": float(args.g_high_ratio),
        "metric_min": float(metric_arr.min()),
        "metric_mean": float(metric_arr.mean()),
        "metric_median": float(np.median(metric_arr)),
        "metric_p75": float(np.percentile(metric_arr, 75)),
        "metric_p90": float(np.percentile(metric_arr, 90)),
        "metric_p95": float(np.percentile(metric_arr, 95)),
        "metric_p99": float(np.percentile(metric_arr, 99)),
        "metric_max": float(metric_arr.max()),
        # Suggested threshold range for selected metric
        "suggested_threshold_p95": float(np.percentile(metric_arr, 95)),
        "suggested_threshold_p99": float(np.percentile(metric_arr, 99)),
        "suggested_range_min_to_p95": [
            float(metric_arr.min()),
            float(np.percentile(metric_arr, 95)),
        ],
        "suggested_range_min_to_p99": [
            float(metric_arr.min()),
            float(np.percentile(metric_arr, 99)),
        ],
    }
    p95_target = summary["suggested_threshold_p95"]

    # Find the image closest to p95 in selected metric
    for row in rows:
        d = abs(float(row[args.metric]) - p95_target)
        if p95_best is None or d < p95_best:
            p95_best = d
            p95_path = Path(row["path"])

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Histogram for selected metric across dataset
    metric_values = np.array([row[args.metric] for row in rows], dtype=np.float64)
    plot_metric_histogram(
        metric_values,
        args.metric,
        args.hist_path,
        bins=args.hist_bins,
        bin_width=args.hist_bin_width,
    )

    # Visualization: random samples of chromaticity points
    if args.vis_n > 0:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:  # pragma: no cover
            raise RuntimeError("matplotlib is required for visualization") from e

        args.vis_dir.mkdir(parents=True, exist_ok=True)
        random.seed(args.seed)
        sample_paths = random.sample(png_paths, k=min(args.vis_n, len(png_paths)))
        for p in sample_paths:
            img = _read_image_lossless(p)
            points = extract_four_features(
                img,
                g_low_ratio=args.g_low_ratio,
                g_high_ratio=args.g_high_ratio,
            )  # (4,2)
            x = points[:, 0]
            y = points[:, 1]
            labels = ["max", "mean", "brightest", "darkest"]

            plt.figure(figsize=(4, 4), dpi=150)
            plt.scatter(x, y, c=["red", "green", "blue", "black"], s=40)
            for i, lab in enumerate(labels):
                plt.text(x[i] + 0.002, y[i] + 0.002, lab, fontsize=7)
            # Max pairwise distance (no lines drawn)
            dists = []
            for i in range(points.shape[0]):
                for j in range(i + 1, points.shape[0]):
                    dists.append(np.linalg.norm(points[i] - points[j]))
            if args.metric == "min_pairwise_dist":
                metric_value = float(np.min(dists)) if dists else 0.0
                metric_short = "min_pairwise"
            else:
                metric_value = float(np.max(dists)) if dists else 0.0
                metric_short = "max_pairwise"
            plt.title(f"{p.name} | {metric_short}={metric_value:.6f}", fontsize=8)
            plt.xlabel("r = R/(R+G+B)")
            plt.ylabel("g = G/(R+G+B)")
            plt.xlim(0.0, 1.0)
            plt.ylim(0.0, 1.0)
            plt.grid(True, linewidth=0.3, alpha=0.4)
            out_path = args.vis_dir / f"{p.stem}_chromaticity.png"
            plt.tight_layout()
            plt.savefig(out_path)
            plt.close()

        # Visualization: the image with largest selected metric value in dataset
        if metric_path is not None:
            p = metric_path
            img = _read_image_lossless(p)
            points = extract_four_features(
                img,
                g_low_ratio=args.g_low_ratio,
                g_high_ratio=args.g_high_ratio,
            )
            x = points[:, 0]
            y = points[:, 1]
            labels = ["max", "mean", "brightest", "darkest"]

            plt.figure(figsize=(4, 4), dpi=150)
            plt.scatter(x, y, c=["red", "green", "blue", "black"], s=40)
            for i, lab in enumerate(labels):
                plt.text(x[i] + 0.002, y[i] + 0.002, lab, fontsize=7)
            plt.title(
                f"MAX in dataset | {p.name} | {args.metric}={float(metric_best):.6f}",
                fontsize=8,
            )
            plt.xlabel("r = R/(R+G+B)")
            plt.ylabel("g = G/(R+G+B)")
            plt.xlim(0.0, 1.0)
            plt.ylim(0.0, 1.0)
            plt.grid(True, linewidth=0.3, alpha=0.4)
            out_path = args.vis_dir / f"{p.stem}_chromaticity_MAX_METRIC.png"
            plt.tight_layout()
            plt.savefig(out_path)
            plt.close()

        # Visualization: the image closest to p95 threshold
        if p95_path is not None:
            p = p95_path
            img = _read_image_lossless(p)
            points = extract_four_features(
                img,
                g_low_ratio=args.g_low_ratio,
                g_high_ratio=args.g_high_ratio,
            )
            x = points[:, 0]
            y = points[:, 1]
            labels = ["max", "mean", "brightest", "darkest"]

            plt.figure(figsize=(4, 4), dpi=150)
            plt.scatter(x, y, c=["red", "green", "blue", "black"], s=40)
            for i, lab in enumerate(labels):
                plt.text(x[i] + 0.002, y[i] + 0.002, lab, fontsize=7)
            plt.title(
                f"P95 in dataset | {p.name} | {args.metric}={p95_target:.6f}",
                fontsize=8,
            )
            plt.xlabel("r = R/(R+G+B)")
            plt.ylabel("g = G/(R+G+B)")
            plt.xlim(0.0, 1.0)
            plt.ylim(0.0, 1.0)
            plt.grid(True, linewidth=0.3, alpha=0.4)
            out_path = args.vis_dir / f"{p.stem}_chromaticity_P95.png"
            plt.tight_layout()
            plt.savefig(out_path)
            plt.close()

    print("Processed:", len(rows))
    print("Metric:", args.metric)
    print("CSV:", args.out_csv)
    print("JSON:", args.out_json)
    print("Histogram:", args.hist_path)
    if args.vis_n > 0:
        print("Vis dir:", args.vis_dir)
        if metric_path is not None:
            print("Max-metric image:", metric_path)
        if p95_path is not None:
            print("P95 image:", p95_path)
    print(f"Suggested thresholds ({args.metric}):")
    print("  p95:", summary["suggested_threshold_p95"])
    print("  p99:", summary["suggested_threshold_p99"])
    print("Suggested compactness range [min, p95]:")
    print("  range:", summary["suggested_range_min_to_p95"])
    print("Suggested compactness range [min, p99]:")
    print("  range:", summary["suggested_range_min_to_p99"])


if __name__ == "__main__":
    main()
