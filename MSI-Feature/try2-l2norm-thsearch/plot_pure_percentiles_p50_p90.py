#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from search_sep_thresholds import (  # noqa: E402
    DEFAULT_PURE_DIR,
    aggregate_metrics_by_combo,
    cache_dataset_metrics,
    combo_token,
    enumerate_combos,
    sample_paths,
)
from find_near_equal_threshold_groups import find_near_equal_groups  # noqa: E402


DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/percentile_rank_results")
DEFAULT_PERCENTILES = (80.0,)
DEFAULT_GROUP_TOLERANCE = 0.005
DEFAULT_GROUP_SIZE = 3
TITLE_FONT_SIZE = 16
LABEL_FONT_SIZE = 16
TICK_FONT_SIZE = 16
LEGEND_FONT_SIZE = 16
PALETTE = ("#d62828", "#1d4ed8", "#f77f00", "#7b2cbf", "#e6399b", "#ffb703")
OUTPUT_SUFFIX = ".svg"


def build_metric_matrix(metric_map: Dict[str, np.ndarray], combo_tokens: Sequence[str]) -> np.ndarray:
    rows = []
    patch_count = None
    for token in combo_tokens:
        values = np.asarray(metric_map[token], dtype=np.float64).reshape(-1)
        if patch_count is None:
            patch_count = int(values.size)
        elif values.size != patch_count:
            raise ValueError(
                f"All combos must have the same patch count. Expected {patch_count}, got {values.size} for combo {token}"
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


def percentile_rank_line_with_tokens(
    metric_matrix: np.ndarray,
    combo_tokens: Sequence[str],
    percentile: float,
) -> Dict[str, object]:
    if metric_matrix.ndim != 2:
        raise ValueError("metric_matrix must be 2D")
    if metric_matrix.shape[0] != len(combo_tokens):
        raise ValueError("combo token count must match metric_matrix row count")
    row_values = np.percentile(metric_matrix, percentile, axis=1)
    order = np.argsort(row_values, kind="stable")
    return {
        "percentile": float(percentile),
        "combo_tokens": [combo_tokens[int(idx)] for idx in order],
        "values": row_values[order],
    }


def find_target_threshold_groups(
    threshold_by_combo: Dict[str, float],
    tolerance: float = DEFAULT_GROUP_TOLERANCE,
    target_group_size: int = DEFAULT_GROUP_SIZE,
) -> List[Dict[str, object]]:
    groups = find_near_equal_groups(
        threshold_by_combo=threshold_by_combo,
        tolerance=tolerance,
        min_group_size=target_group_size,
    )
    return [group for group in groups if int(group["group_size"]) == target_group_size]


def plot_percentile_ranks(
    ranked_line: Dict[str, object],
    out_path: Path,
    percentile: float,
    threshold_groups: Sequence[Dict[str, object]],
) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f3f4f6")
    values = np.asarray(ranked_line["values"], dtype=np.float64)
    combo_tokens = list(ranked_line["combo_tokens"])
    x = np.arange(1, values.size + 1, dtype=np.int64)

    ax.plot(
        x,
        values,
        linewidth=2.8,
        color=PALETTE[0],
        label=f"p{int(percentile)}",
    )

    token_to_rank = {token: idx + 1 for idx, token in enumerate(combo_tokens)}
    y_min = float(values.min()) if values.size else 0.0
    y_max = float(values.max()) if values.size else 1.0
    y_span = max(y_max - y_min, 1e-6)
    annotation_base = y_max + 0.05 * y_span

    for group_idx, group in enumerate(threshold_groups):
        ranks = sorted(token_to_rank[token] for token in group["combo_tokens"] if token in token_to_rank)
        if len(ranks) != len(group["combo_tokens"]):
            continue
        x0 = ranks[0]
        x1 = ranks[-1]
        band_color = "#cbd5e1" if group_idx % 2 == 0 else "#bfdbfe"
        ax.axvspan(x0 - 0.5, x1 + 0.5, color=band_color, alpha=0.35, zorder=0)
        label_x = 0.5 * (x0 + x1)
        label_y = annotation_base + group_idx * 0.08 * y_span
        label = "-".join(group["combo_tokens"])
        ax.text(
            label_x,
            label_y,
            label,
            ha="center",
            va="bottom",
            fontsize=LABEL_FONT_SIZE - 2,
            color="#0f172a",
            rotation=0,
        )
        ax.plot(
            [label_x, label_x],
            [label_y - 0.02 * y_span, values[x0 - 1]],
            color="#64748b",
            linewidth=0.8,
            alpha=0.8,
        )

    ax.set_xlabel("Combo rank (sorted by percentile value)", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(f"p{int(percentile)} value", fontsize=LABEL_FONT_SIZE)
    ax.set_title("Pure combo threshold ranks", fontsize=TITLE_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.35, color="#9ca3af")
    ax.legend(frameon=False, fontsize=LEGEND_FONT_SIZE)
    ax.set_ylim(y_min - 0.05 * y_span, annotation_base + max(len(threshold_groups), 1) * 0.10 * y_span)
    for spine in ax.spines.values():
        spine.set_color("#94a3b8")
        spine.set_linewidth(1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(OUTPUT_SUFFIX), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def summarize_percentiles(ranked_lines: Dict[float, np.ndarray]) -> Dict[str, object]:
    return {f"p{int(percentile)}": values.tolist() for percentile, values in ranked_lines.items()}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute pure-only combo p80 ranks and annotate near-equal threshold groups.")
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--percentiles", type=float, nargs="+", default=list(DEFAULT_PERCENTILES))
    parser.add_argument("--group_tolerance", type=float, default=DEFAULT_GROUP_TOLERANCE)
    parser.add_argument("--group_size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    combos = enumerate_combos()
    combo_tokens = [combo_token(combo) for combo in combos]
    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    if not pure_paths:
        raise ValueError(f"No .npy files found for pure dataset: {args.pure_dir}")

    cache = cache_dataset_metrics(
        paths=pure_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        workers=args.workers,
        label="pure",
    )
    metric_map = aggregate_metrics_by_combo(cache, combo_tokens)
    metric_matrix = build_metric_matrix(metric_map, combo_tokens)
    percentiles = tuple(float(p) for p in args.percentiles)
    ranked_lines = percentile_rank_lines(metric_matrix, percentiles=percentiles)
    if len(percentiles) != 1 or not np.isclose(percentiles[0], 80.0):
        raise ValueError("This plotting script now supports only a single percentile: p80.")
    ranked_line = percentile_rank_line_with_tokens(
        metric_matrix=metric_matrix,
        combo_tokens=combo_tokens,
        percentile=percentiles[0],
    )
    threshold_by_combo = {
        token: float(np.percentile(np.asarray(metric_map[token], dtype=np.float64).reshape(-1), percentiles[0]))
        for token in combo_tokens
    }
    threshold_groups = find_target_threshold_groups(
        threshold_by_combo=threshold_by_combo,
        tolerance=args.group_tolerance,
        target_group_size=args.group_size,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "pure_p50_p90_metric_matrix.npy", metric_matrix)
    np.savez(
        args.output_dir / "pure_p50_p90_percentile_ranks.npz",
        **{f"p{int(p)}": v for p, v in ranked_lines.items()},
    )
    plot_percentile_ranks(
        ranked_line=ranked_line,
        out_path=args.output_dir / "pure_p50_p90_percentile_ranks",
        percentile=percentiles[0],
        threshold_groups=threshold_groups,
    )
    summary = {
        "dataset": "pure",
        "metric_name": "Q90(theta)",
        "num_images": len(pure_paths),
        "num_combos": len(combo_tokens),
        "num_patches": int(metric_matrix.shape[1]) if metric_matrix.ndim == 2 else 0,
        "matrix_shape": list(metric_matrix.shape),
        "percentiles": list(percentiles),
        "ranked_percentiles": summarize_percentiles(ranked_lines),
        "threshold_group_tolerance": float(args.group_tolerance),
        "threshold_group_size": int(args.group_size),
        "threshold_groups": threshold_groups,
    }
    out_path = args.output_dir / "pure_p50_p90_percentile_rank_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
