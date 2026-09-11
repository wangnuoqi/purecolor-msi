#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from search_sep_thresholds import (
    DEFAULT_MIX_DIR,
    DEFAULT_PURE_DIR,
    aggregate_metrics_by_combo,
    cache_dataset_metrics,
    combo_token,
    enumerate_combos,
    sample_paths,
)


DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/median_hist_results")
Y_AXIS_MAX = 0.12
Y_AXIS_STEP = 0.01


def normalized_histogram(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=bins)
    total = int(np.sum(counts))
    if total <= 0:
        return np.zeros((len(bins) - 1,), dtype=np.float64)
    return counts.astype(np.float64) / float(total)


def histogram_quantile_summary(histograms: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    if not histograms:
        raise ValueError("histograms must not be empty")
    stacked = np.stack([histograms[token] for token in sorted(histograms.keys())], axis=0)
    return {
        "median": np.median(stacked, axis=0),
        "q25": np.percentile(stacked, 25.0, axis=0),
        "q75": np.percentile(stacked, 75.0, axis=0),
    }


def global_hist_bins(
    metric_maps: Sequence[Dict[str, np.ndarray]],
    bin_width: float,
    upper_percentile: float = 99.0,
    max_bins: int = 80,
    min_bins: int = 30,
) -> np.ndarray:
    arrays = [arr for metric_map in metric_maps for arr in metric_map.values() if arr.size > 0]
    merged = np.concatenate(arrays, axis=0) if arrays else np.zeros((0,), dtype=np.float64)
    if merged.size == 0:
        return np.arange(0.0, 1.0 + bin_width, bin_width, dtype=np.float64)
    merged = merged[np.isfinite(merged)]
    if merged.size == 0:
        return np.arange(0.0, 1.0 + bin_width, bin_width, dtype=np.float64)

    lo = 0.0
    hi = float(np.percentile(merged, upper_percentile))
    hi = max(hi, bin_width)
    effective_width = float(bin_width)
    num_bins = int(round((hi - lo) / effective_width)) if hi > lo else 1
    if num_bins < min_bins and hi > lo:
        effective_width = max((hi - lo) / float(min_bins), 1e-4)
        num_bins = int(round((hi - lo) / effective_width)) if hi > lo else 1
    hi = effective_width * math.ceil(hi / effective_width)
    if num_bins > max_bins:
        effective_width = max((hi - lo) / float(max_bins), 1e-4)
        hi = lo + max_bins * effective_width
    return np.arange(lo, hi + effective_width, effective_width, dtype=np.float64)


def build_histograms(metric_map: Dict[str, np.ndarray], bins: np.ndarray) -> Dict[str, np.ndarray]:
    return {token: normalized_histogram(values, bins) for token, values in metric_map.items()}


def aggregate_histogram(metric_map: Dict[str, np.ndarray], bins: np.ndarray) -> np.ndarray:
    arrays = [values for values in metric_map.values() if values.size > 0]
    merged = np.concatenate(arrays, axis=0) if arrays else np.zeros((0,), dtype=np.float64)
    return normalized_histogram(merged, bins)


def plot_median_histogram(
    summary: Dict[str, np.ndarray],
    bins: np.ndarray,
    dataset_label: str,
    out_path: Path,
) -> None:
    centers = 0.5 * (bins[:-1] + bins[1:])
    widths = np.diff(bins)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        centers,
        summary["median"],
        width=widths,
        align="center",
        color="#0F4D92" if dataset_label == "pure" else "#B64342",
        alpha=0.32,
        edgecolor="none",
        label="Median histogram",
    )
    ax.plot(centers, summary["median"], color="#0F4D92" if dataset_label == "pure" else "#B64342", linewidth=2.0)
    ax.fill_between(centers, summary["q25"], summary["q75"], color="#6c757d", alpha=0.22, label="IQR across combos")
    ax.set_xlabel("Patch metric Q90(theta)")
    ax.set_ylabel("Probability")
    ax.set_title(f"{dataset_label.capitalize()} median histogram across 84 combos")
    ax.set_ylim(0.0, Y_AXIS_MAX)
    ax.set_yticks(np.arange(0.0, Y_AXIS_MAX + 0.5 * Y_AXIS_STEP, Y_AXIS_STEP))
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_aggregate_histogram(
    hist: np.ndarray,
    bins: np.ndarray,
    dataset_label: str,
    out_path: Path,
) -> None:
    centers = 0.5 * (bins[:-1] + bins[1:])
    widths = np.diff(bins)
    color = "#0F4D92" if dataset_label == "pure" else "#B64342"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        centers,
        hist,
        width=widths,
        align="center",
        color=color,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_xlabel("Patch metric Q90(theta)")
    ax.set_ylabel("Probability")
    ax.set_title(f"{dataset_label.capitalize()} aggregated histogram across all combos")
    ax.set_ylim(0.0, Y_AXIS_MAX)
    ax.set_yticks(np.arange(0.0, Y_AXIS_MAX + 0.5 * Y_AXIS_STEP, Y_AXIS_STEP))
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def payload_for_summary(
    bins: np.ndarray,
    pure_aggregate: np.ndarray,
    mix_aggregate: np.ndarray,
    pure_summary: Dict[str, np.ndarray],
    mix_summary: Dict[str, np.ndarray],
    args: argparse.Namespace,
) -> Dict[str, object]:
    return {
        "metric_name": "Q90(theta)",
        "num_combos": 84,
        "bin_edges": bins.tolist(),
        "pure": {
            "aggregate": pure_aggregate.tolist(),
            "median": pure_summary["median"].tolist(),
            "q25": pure_summary["q25"].tolist(),
            "q75": pure_summary["q75"].tolist(),
        },
        "mix": {
            "aggregate": mix_aggregate.tolist(),
            "median": mix_summary["median"].tolist(),
            "q25": mix_summary["q25"].tolist(),
            "q75": mix_summary["q75"].tolist(),
        },
        "num_pure_images": int(args.num_pure),
        "num_mix_images": int(args.num_mix),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "bin_width": float(args.bin_width),
        "workers": int(args.workers),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot pure/mix median histograms across all 84 L2 combo metrics.")
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--num_mix", type=int, default=60)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--bin_width", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    combos = enumerate_combos()
    combo_tokens = [combo_token(combo) for combo in combos]

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    if not pure_paths:
        raise ValueError(f"No .npy files found in pure_dir: {args.pure_dir}")
    if not mix_paths:
        raise ValueError(f"No .npy files found in mix_dir: {args.mix_dir}")

    pure_cache = cache_dataset_metrics(
        paths=pure_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        workers=args.workers,
        label="pure",
    )
    mix_cache = cache_dataset_metrics(
        paths=mix_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        workers=args.workers,
        label="mix",
    )

    pure_metrics = aggregate_metrics_by_combo(pure_cache, combo_tokens)
    mix_metrics = aggregate_metrics_by_combo(mix_cache, combo_tokens)
    bins = global_hist_bins([pure_metrics, mix_metrics], bin_width=args.bin_width)

    pure_histograms = build_histograms(pure_metrics, bins)
    mix_histograms = build_histograms(mix_metrics, bins)
    pure_aggregate = aggregate_histogram(pure_metrics, bins)
    mix_aggregate = aggregate_histogram(mix_metrics, bins)
    pure_summary = histogram_quantile_summary(pure_histograms)
    mix_summary = histogram_quantile_summary(mix_histograms)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_aggregate_histogram(pure_aggregate, bins, "pure", args.output_dir / "pure_aggregate_hist")
    plot_aggregate_histogram(mix_aggregate, bins, "mix", args.output_dir / "mix_aggregate_hist")
    plot_median_histogram(pure_summary, bins, "pure", args.output_dir / "pure_median_hist")
    plot_median_histogram(mix_summary, bins, "mix", args.output_dir / "mix_median_hist")

    summary_path = args.output_dir / "median_hist_summary.json"
    summary_path.write_text(
        json.dumps(payload_for_summary(bins, pure_aggregate, mix_aggregate, pure_summary, mix_summary, args), indent=2),
        encoding="utf-8",
    )
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
