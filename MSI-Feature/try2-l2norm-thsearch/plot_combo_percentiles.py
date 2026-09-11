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


DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/percentile_rank_results")
DEFAULT_PERCENTILES = (80.0, 90.0, 95.0)
TITLE_FONT_SIZE = 16
LABEL_FONT_SIZE = 16
TICK_FONT_SIZE = 16
LEGEND_FONT_SIZE = 16
OUTPUT_SUFFIXES = (".svg",)
PALETTE = ("#d62828", "#1d4ed8", "#f77f00", "#7b2cbf", "#e6399b", "#ffb703")


def build_metric_matrix(metric_map: Dict[str, np.ndarray], combo_tokens: Sequence[str]) -> np.ndarray:
    rows = []
    patch_count = None
    for token in combo_tokens:
        values = np.asarray(metric_map[token], dtype=np.float64).reshape(-1)
        if patch_count is None:
            patch_count = int(values.size)
        elif values.size != patch_count:
            raise ValueError(
                f"All combos must have the same patch count. "
                f"Expected {patch_count}, got {values.size} for combo {token}"
            )
        rows.append(values)
    if not rows:
        return np.zeros((0, 0), dtype=np.float64)
    return np.stack(rows, axis=0)


def percentile_rank_lines(
    metric_matrix: np.ndarray,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
) -> Dict[float, np.ndarray]:
    if metric_matrix.ndim != 2:
        raise ValueError("metric_matrix must be 2D")
    out: Dict[float, np.ndarray] = {}
    for percentile in percentiles:
        row_values = np.percentile(metric_matrix, percentile, axis=1)
        out[float(percentile)] = np.sort(row_values)
    return out


def plot_percentile_ranks(
    ranked_lines: Dict[float, np.ndarray],
    dataset_label: str,
    out_path: Path,
    percentiles: Sequence[float],
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f3f4f6")
    x = np.arange(1, next(iter(ranked_lines.values())).size + 1, dtype=np.int64)

    for idx, percentile in enumerate(percentiles):
        values = ranked_lines[float(percentile)]
        ax.plot(
            x,
            values,
            linewidth=2.4,
            color=PALETTE[idx % len(PALETTE)],
            label=f"p{int(percentile)}",
        )

    ax.set_xlabel("Combo rank (sorted by percentile value)", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel("Percentile value", fontsize=LABEL_FONT_SIZE)
    ax.set_title(f"{dataset_label.capitalize()} combo percentile ranks", fontsize=TITLE_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.35, color="#9ca3af")
    ax.legend(frameon=False, fontsize=LEGEND_FONT_SIZE)
    for spine in ax.spines.values():
        spine.set_color("#94a3b8")
        spine.set_linewidth(1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in OUTPUT_SUFFIXES:
        fig.savefig(out_path.with_suffix(suffix), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def summarize_percentiles(ranked_lines: Dict[float, np.ndarray]) -> Dict[str, object]:
    return {
        f"p{int(percentile)}": values.tolist()
        for percentile, values in ranked_lines.items()
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute combo-wise percentile ranks for pure and mix patch metric matrices."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--num_mix", type=int, default=60)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--percentiles", type=float, nargs="+", default=list(DEFAULT_PERCENTILES))
    parser.add_argument("--workers", type=int, default=1)
    return parser


def process_dataset(
    *,
    dataset_label: str,
    paths: Sequence[Path],
    combos: Sequence[Tuple[int, int, int]],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    percentiles: Sequence[float],
    workers: int,
    output_dir: Path,
) -> Dict[str, object]:
    if not paths:
        raise ValueError(f"No .npy files found for {dataset_label}")

    combo_tokens = [combo_token(combo) for combo in combos]
    cache = cache_dataset_metrics(
        paths=paths,
        combos=combos,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        workers=workers,
        label=dataset_label,
    )
    metric_map = aggregate_metrics_by_combo(cache, combo_tokens)
    metric_matrix = build_metric_matrix(metric_map, combo_tokens)
    ranked_lines = percentile_rank_lines(metric_matrix, percentiles=percentiles)

    np.save(output_dir / f"{dataset_label}_metric_matrix.npy", metric_matrix)
    np.savez(
        output_dir / f"{dataset_label}_percentile_ranks.npz",
        **{f"p{int(p)}": v for p, v in ranked_lines.items()},
    )
    plot_percentile_ranks(
        ranked_lines,
        dataset_label=dataset_label,
        out_path=output_dir / f"{dataset_label}_percentile_ranks",
        percentiles=percentiles,
    )

    return {
        "dataset": dataset_label,
        "num_images": len(paths),
        "num_combos": len(combo_tokens),
        "num_patches": int(metric_matrix.shape[1]) if metric_matrix.ndim == 2 else 0,
        "matrix_shape": list(metric_matrix.shape),
        "percentiles": summarize_percentiles(ranked_lines),
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    combos = enumerate_combos()
    percentiles = tuple(float(p) for p in args.percentiles)

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pure_summary = process_dataset(
        dataset_label="pure",
        paths=pure_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        percentiles=percentiles,
        workers=args.workers,
        output_dir=args.output_dir,
    )
    mix_summary = process_dataset(
        dataset_label="mix",
        paths=mix_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        percentiles=percentiles,
        workers=args.workers,
        output_dir=args.output_dir,
    )

    summary = {
        "metric_name": "L2-normalized patch metric",
        "num_combos": len(combos),
        "percentiles": list(percentiles),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "pure": pure_summary,
        "mix": mix_summary,
    }
    (args.output_dir / "percentile_rank_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
