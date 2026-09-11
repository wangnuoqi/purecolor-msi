#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Mapping

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_REPORT_JSON = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/vis/rgb_range_issue_report.json")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/vis")
DEFAULT_OUTPUT_NAME = "rgb_distribution_overview.png"
CHANNEL_NAMES = ("R", "G", "B")
CHANNEL_COLORS = {"R": "#d1495b", "G": "#2a9d8f", "B": "#457b9d"}


def load_report_payload(report_json: Path) -> Dict[str, object]:
    return json.loads(report_json.read_text(encoding="utf-8"))


def build_plot_arrays(payload: Mapping[str, object]) -> Dict[str, object]:
    image_stats = payload.get("images", [])
    rows = list(image_stats) if isinstance(image_stats, list) else []

    global_mean = np.asarray([float(row["global_mean"]) for row in rows], dtype=np.float64)
    dark_pixel_ratio = np.asarray([float(row["dark_pixel_ratio"]) for row in rows], dtype=np.float64)
    dark_pixel_ratio_ppm = dark_pixel_ratio * 1_000_000.0

    channel_mean: Dict[str, np.ndarray] = {}
    channel_p99: Dict[str, np.ndarray] = {}
    for channel_idx, channel_name in enumerate(CHANNEL_NAMES):
        channel_mean[channel_name] = np.asarray(
            [float(row["per_channel_mean"][channel_idx]) for row in rows],
            dtype=np.float64,
        )
        channel_p99[channel_name] = np.asarray(
            [float(row["per_channel_p99"][channel_idx]) for row in rows],
            dtype=np.float64,
        )

    return {
        "global_mean": global_mean,
        "dark_pixel_ratio": dark_pixel_ratio,
        "dark_pixel_ratio_ppm": dark_pixel_ratio_ppm,
        "channel_mean": channel_mean,
        "channel_p99": channel_p99,
    }


def sample_rgb_pixels(
    payload: Mapping[str, object],
    max_pixels_per_image: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sampled_channels = {name: [] for name in CHANNEL_NAMES}
    image_stats = payload.get("images", [])
    rows = list(image_stats) if isinstance(image_stats, list) else []

    for row in rows:
        file_path = Path(str(row.get("file_path", "")))
        if not file_path.exists():
            continue
        cube = np.load(file_path)
        if cube.ndim != 3 or cube.shape[-1] != 3:
            continue
        flat = cube.reshape(-1, 3)
        if flat.size == 0:
            continue
        sample_size = min(max_pixels_per_image, flat.shape[0])
        selected = flat if sample_size == flat.shape[0] else flat[rng.choice(flat.shape[0], size=sample_size, replace=False)]
        for channel_idx, channel_name in enumerate(CHANNEL_NAMES):
            sampled_channels[channel_name].append(selected[:, channel_idx].astype(np.float64, copy=False))

    return {
        channel_name: (
            np.concatenate(parts) if parts else np.asarray([], dtype=np.float64)
        )
        for channel_name, parts in sampled_channels.items()
    }


def _hist_bins(values: np.ndarray, count: int = 36) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.linspace(0.0, 1.0, count + 1)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if np.isclose(lo, hi):
        hi = lo + 1.0
    return np.linspace(lo, hi, count + 1)


def compute_focus_range(
    values: np.ndarray | list[float],
    lower: float = 1.0,
    upper: float = 99.0,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 1.0
    lo = float(np.percentile(arr, lower))
    hi = float(np.percentile(arr, upper))
    if np.isclose(lo, hi):
        lo = float(np.min(arr))
        hi = float(np.max(arr))
    if np.isclose(lo, hi):
        hi = lo + 1.0
    return lo, hi


def _plot_single_hist(
    ax: plt.Axes,
    values: np.ndarray,
    title: str,
    color: str,
    xlabel: str,
    focus_upper: float = 99.0,
) -> None:
    lo, hi = compute_focus_range(values, lower=0.0, upper=focus_upper)
    focus_values = np.asarray(values, dtype=np.float64)
    ax.hist(focus_values, bins=np.linspace(lo, hi, 32), color=color, alpha=0.85, edgecolor="white", linewidth=0.6)
    ax.set_xlim(lo, hi)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    median = float(np.median(focus_values)) if focus_values.size else 0.0
    ax.axvline(median, color="#111111", linestyle="--", linewidth=1.2, alpha=0.6)


def _plot_channel_hist_group(
    ax: plt.Axes,
    channel_map: Mapping[str, np.ndarray],
    title: str,
    xlabel: str,
    focus_upper: float = 99.0,
    log_y: bool = False,
) -> None:
    combined = [np.asarray(channel_map[name], dtype=np.float64) for name in CHANNEL_NAMES]
    non_empty = [arr for arr in combined if arr.size > 0]
    merged = np.concatenate(non_empty) if non_empty else np.asarray([], dtype=np.float64)
    lo, hi = compute_focus_range(merged, lower=0.0, upper=focus_upper)
    bins = np.linspace(lo, hi, 36)
    for channel_name in CHANNEL_NAMES:
        values = np.asarray(channel_map[channel_name], dtype=np.float64)
        ax.hist(
            values,
            bins=bins,
            histtype="step",
            linewidth=2.0,
            color=CHANNEL_COLORS[channel_name],
            label=channel_name,
        )
        if values.size:
            ax.axvline(float(np.median(values)), color=CHANNEL_COLORS[channel_name], linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlim(lo, hi)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.legend(frameon=False)
    if log_y:
        ax.set_yscale("log")


def plot_rgb_distribution_overview(
    plot_arrays: Mapping[str, object],
    sampled_pixels: Mapping[str, np.ndarray],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.5))
    fig.patch.set_facecolor("#f7f4ea")

    _plot_single_hist(
        axes[0, 0],
        np.asarray(plot_arrays["global_mean"], dtype=np.float64),
        "Global Mean Distribution",
        "#264653",
        "Global mean",
        focus_upper=99.0,
    )
    _plot_single_hist(
        axes[0, 1],
        np.asarray(plot_arrays["dark_pixel_ratio_ppm"], dtype=np.float64),
        "Dark Pixel Ratio Distribution",
        "#e9c46a",
        "Dark pixel ratio (ppm)",
        focus_upper=99.5,
    )
    _plot_channel_hist_group(
        axes[0, 2],
        plot_arrays["channel_mean"],
        "Channel Mean Distribution",
        "Per-image channel mean",
        focus_upper=99.0,
    )
    _plot_channel_hist_group(
        axes[1, 0],
        plot_arrays["channel_p99"],
        "Channel p99 Distribution",
        "Per-image channel p99",
        focus_upper=99.0,
    )
    _plot_channel_hist_group(
        axes[1, 1],
        sampled_pixels,
        "Sampled Pixel Value Distribution",
        "Sampled pixel value",
        focus_upper=99.5,
        log_y=True,
    )

    axes[1, 2].axis("off")
    total_images = int(np.asarray(plot_arrays["global_mean"]).size)
    sampled_count = int(sum(np.asarray(sampled_pixels[name]).size for name in CHANNEL_NAMES))
    axes[1, 2].text(
        0.0,
        1.0,
        "\n".join(
            [
                "RGB Distribution Overview",
                f"Images: {total_images}",
                f"Sampled channel values: {sampled_count}",
                "",
                "Display notes",
                "Main body expanded by percentile range",
                "Dark ratio shown in ppm",
                "Pixel histogram uses log-y for tail visibility",
            ]
        ),
        va="top",
        ha="left",
        fontsize=12,
        color="#222222",
    )

    fig.suptitle("Dataset RGB Distribution Overview", fontsize=18, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize overall RGB distribution histograms from range-analysis JSON.")
    parser.add_argument("--report_json", type=Path, default=DEFAULT_REPORT_JSON, help="Input JSON generated by analyze_rgb_range_issues.py")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for the overview figure")
    parser.add_argument("--output_name", type=str, default=DEFAULT_OUTPUT_NAME, help="Output figure filename")
    parser.add_argument("--max_pixels_per_image", type=int, default=5000, help="Maximum sampled pixels per image for the pixel histogram")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for pixel sampling")
    args = parser.parse_args()

    payload = load_report_payload(args.report_json)
    plot_arrays = build_plot_arrays(payload)
    sampled_pixels = sample_rgb_pixels(payload, max_pixels_per_image=args.max_pixels_per_image, seed=args.seed)
    output_path = args.output_dir / args.output_name
    plot_rgb_distribution_overview(plot_arrays, sampled_pixels, output_path)
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
