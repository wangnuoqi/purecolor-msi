#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from search_sep_thresholds import (  # noqa: E402
    DEFAULT_PURE_DIR,
    compute_patch_metrics_for_combo,
    load_l2_module,
    sample_paths,
)


DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/stage1_hist_demo")
DEFAULT_COMBO_TOKEN = "278"
DEFAULT_PERCENTILES = (50.0, 60.0, 70.0, 80.0, 90.0)
TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 16
TICK_FONT_SIZE = 13
LEGEND_FONT_SIZE = 13


def combo_from_token(combo_token: str) -> Tuple[int, int, int]:
    token = str(combo_token).strip()
    if len(token) != 3 or not token.isdigit():
        raise ValueError(f"combo_token must be a 3-digit string like 278, got {combo_token!r}")
    combo = tuple(int(ch) for ch in token)
    if len(set(combo)) != 3:
        raise ValueError(f"combo_token must contain 3 distinct channels, got {combo_token!r}")
    if min(combo) < 1 or max(combo) > 9:
        raise ValueError(f"combo_token channels must be within [1, 9], got {combo_token!r}")
    return combo


def compute_percentile_summary(
    values: np.ndarray,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("values must not be empty")
    return {
        f"p{int(percentile)}": float(np.percentile(arr, float(percentile)))
        for percentile in percentiles
    }


def collect_theta_values(
    pure_paths: Sequence[Path],
    combo: Tuple[int, int, int],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> np.ndarray:
    mod = load_l2_module()
    per_image_values = []
    for idx, path in enumerate(pure_paths, start=1):
        cube = np.load(path)
        cube_norm = mod._normalize_cube(cube)
        metrics = compute_patch_metrics_for_combo(
            mod=mod,
            cube_norm=cube_norm,
            combo=combo,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        if metrics.size > 0:
            per_image_values.append(metrics.reshape(-1))
        print(f"[collect] {idx}/{len(pure_paths)} images", flush=True)
    if not per_image_values:
        raise ValueError("No patch theta values were extracted.")
    return np.concatenate(per_image_values, axis=0)


def plot_theta_histogram(
    theta_values: np.ndarray,
    percentile_summary: Dict[str, float],
    combo_token: str,
    num_images: int,
    out_path: Path,
    bins: int = 45,
) -> None:
    values = np.asarray(theta_values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("theta_values must not be empty")

    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f3f4f6")
    ax.hist(values, bins=max(5, int(bins)), color="#1d4e89", alpha=0.88, edgecolor="white", linewidth=0.6)

    palette = {
        "p50": "#1f2937",
        "p60": "#2563eb",
        "p70": "#059669",
        "p80": "#cc3333",
        "p90": "#7c3aed",
    }
    legend_handles = []
    for label, value in percentile_summary.items():
        color = palette.get(label, "#495057")
        linewidth = 2.2 if label == "p80" else 1.6
        linestyle = "-" if label == "p80" else "--"
        alpha = 0.95
        ax.axvline(value, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha)
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                alpha=alpha,
                label=label,
            )
        )

    ax.set_xlabel("Patch theta", fontsize=AXIS_LABEL_FONT_SIZE, fontweight="bold")
    ax.set_ylabel("Patch count", fontsize=AXIS_LABEL_FONT_SIZE, fontweight="bold")
    ax.set_title(f"combo {combo_token} stage1 theta histogram", fontsize=TITLE_FONT_SIZE, fontweight="bold")
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE, width=1.2)
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight("bold")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.28, color="#94a3b8")
    legend = ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=LEGEND_FONT_SIZE,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")

    summary_lines = [
        f"images={num_images}",
        f"patches={values.size}",
        f"p50={percentile_summary['p50']:.4f}",
        f"p90={percentile_summary['p90']:.4f}",
    ]
    ax.text(
        0.985,
        0.985,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        fontweight="bold",
        color="#111827",
        bbox={"facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.9, "pad": 3.0},
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06, dpi=220 if out_path.suffix.lower() == ".png" else None)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot a stage1 patch-theta histogram demo for a single combo on pure training data."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--combo_token", type=str, default=DEFAULT_COMBO_TOKEN)
    parser.add_argument("--num_pure", type=int, default=50)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--bins", type=int, default=45)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    combo = combo_from_token(args.combo_token)
    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    if not pure_paths:
        raise ValueError(f"No .npy files found for pure dataset: {args.pure_dir}")

    theta_values = collect_theta_values(
        pure_paths=pure_paths,
        combo=combo,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    percentile_summary = compute_percentile_summary(theta_values, percentiles=DEFAULT_PERCENTILES)

    png_path = args.output_dir / f"combo_{args.combo_token}_stage1_theta_hist.png"
    svg_path = args.output_dir / f"combo_{args.combo_token}_stage1_theta_hist.svg"
    plot_theta_histogram(
        theta_values=theta_values,
        percentile_summary=percentile_summary,
        combo_token=args.combo_token,
        num_images=len(pure_paths),
        out_path=png_path,
        bins=args.bins,
    )
    plot_theta_histogram(
        theta_values=theta_values,
        percentile_summary=percentile_summary,
        combo_token=args.combo_token,
        num_images=len(pure_paths),
        out_path=svg_path,
        bins=args.bins,
    )

    summary = {
        "combo_token": args.combo_token,
        "combo_channels": list(combo),
        "num_images": int(len(pure_paths)),
        "num_patches": int(theta_values.size),
        "percentiles": percentile_summary,
        "stage1_threshold": float(percentile_summary["p90"]),
        "pure_paths": [str(path) for path in pure_paths],
        "png_path": str(png_path),
        "svg_path": str(svg_path),
    }
    json_path = args.output_dir / f"combo_{args.combo_token}_stage1_theta_hist_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
