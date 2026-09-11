#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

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


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/chained_threshold_group_results"
)


def combo_channels(token: str) -> List[int]:
    return [int(ch) for ch in token]


def compute_combo_thresholds(
    metric_map: Dict[str, np.ndarray],
    combo_tokens: Sequence[str],
    percentile: float,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for token in combo_tokens:
        values = np.asarray(metric_map[token], dtype=np.float64).reshape(-1)
        if values.size == 0:
            raise ValueError(f"Combo {token} has no patch metrics.")
        out[token] = float(np.percentile(values, percentile))
    return out


def chained_threshold_groups(
    threshold_by_combo: Dict[str, float],
    max_delta: float,
    max_group_span: float,
    min_combo_count: int,
) -> List[Dict[str, object]]:
    if max_delta < 0:
        raise ValueError("max_delta must be >= 0")
    if max_group_span < 0:
        raise ValueError("max_group_span must be >= 0")
    if min_combo_count <= 0:
        raise ValueError("min_combo_count must be > 0")
    if not threshold_by_combo:
        return []

    pairs = sorted(
        [(token, float(value)) for token, value in threshold_by_combo.items()],
        key=lambda item: (item[1], item[0]),
    )
    groups_raw = [[pairs[0]]]
    for token, value in pairs[1:]:
        prev_value = groups_raw[-1][-1][1]
        group_start_value = groups_raw[-1][0][1]
        if value - prev_value <= max_delta and value - group_start_value <= max_group_span:
            groups_raw[-1].append((token, value))
        else:
            groups_raw.append([(token, value)])

    groups: List[Dict[str, object]] = []
    for selected_pairs in groups_raw:
        if len(selected_pairs) < min_combo_count:
            continue
        selected_tokens = [token for token, _ in selected_pairs]
        selected_thresholds = np.asarray([value for _, value in selected_pairs], dtype=np.float64)
        groups.append(
            {
                "combo_count": len(selected_tokens),
                "combo_tokens": selected_tokens,
                "combo_channels": [combo_channels(token) for token in selected_tokens],
                "pure_threshold_values": selected_thresholds.tolist(),
                "pure_threshold_min": float(np.min(selected_thresholds)),
                "pure_threshold_max": float(np.max(selected_thresholds)),
                "pure_threshold_median": float(np.median(selected_thresholds)),
                "pure_threshold_mean": float(np.mean(selected_thresholds)),
                "pure_threshold_std": float(np.std(selected_thresholds)),
            }
        )

    groups.sort(key=lambda row: float(row["pure_threshold_min"]))
    return groups


def empirical_keep_rate(values: np.ndarray, threshold: float) -> float:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr < threshold))


def summarize(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def evaluate_group_on_datasets(
    group: Dict[str, object],
    pure_metric_map: Dict[str, np.ndarray],
    mix_metric_map: Dict[str, np.ndarray],
) -> Dict[str, object]:
    fixed_threshold = float(group["pure_threshold_median"])
    tokens = list(group["combo_tokens"])
    channels = list(group["combo_channels"])

    per_combo: List[Dict[str, object]] = []
    pure_rates: List[float] = []
    mix_rates: List[float] = []
    for token, token_channels in zip(tokens, channels):
        pure_rate = empirical_keep_rate(pure_metric_map[token], fixed_threshold)
        mix_rate = empirical_keep_rate(mix_metric_map[token], fixed_threshold)
        pure_rates.append(pure_rate)
        mix_rates.append(mix_rate)
        per_combo.append(
            {
                "combo_token": token,
                "combo_channels": token_channels,
                "pure_threshold": fixed_threshold,
                "pure_keep_rate": pure_rate,
                "mix_keep_rate": mix_rate,
                "mix_percentile_of_threshold": 100.0 * mix_rate,
            }
        )

    out = dict(group)
    out["fixed_threshold"] = fixed_threshold
    out["pure_keep_rate_summary"] = summarize(pure_rates)
    out["mix_keep_rate_summary"] = summarize(mix_rates)
    out["per_combo"] = per_combo
    return out


def plot_threshold_groups(
    threshold_by_combo: Dict[str, float],
    groups: Sequence[Dict[str, object]],
    percentile: float,
    out_path: Path,
) -> None:
    pairs = sorted(threshold_by_combo.items(), key=lambda item: (float(item[1]), item[0]))
    fig, ax = plt.subplots(figsize=(14.0, 7.2))
    palette = list(plt.cm.tab20.colors)
    token_to_group_idx: Dict[str, int] = {}
    for idx, group in enumerate(groups):
        for token in group["combo_tokens"]:
            token_to_group_idx[str(token)] = idx

    xs = np.arange(len(pairs), dtype=np.int64)
    ys = np.asarray([float(value) for _, value in pairs], dtype=np.float64)
    ax.plot(xs, ys, color="#A5A9B5", linewidth=1.0, alpha=0.7, zorder=1)

    for idx, (token, value) in enumerate(pairs):
        group_idx = token_to_group_idx.get(token, -1)
        color = "#B9BDC8" if group_idx < 0 else palette[group_idx % len(palette)]
        ax.scatter(idx, value, color=color, edgecolor="black", linewidth=0.4, s=48, zorder=3)
        label = f"{token}\n{combo_channels(token)}"
        ax.annotate(label, (idx, value), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.4)

    for idx, group in enumerate(groups):
        group_tokens = set(group["combo_tokens"])
        group_positions = [pos for pos, (token, _) in enumerate(pairs) if token in group_tokens]
        if not group_positions:
            continue
        color = palette[idx % len(palette)]
        ax.axvspan(min(group_positions) - 0.5, max(group_positions) + 0.5, color=color, alpha=0.10, zorder=0)
        ax.axhline(float(group["fixed_threshold"]) if "fixed_threshold" in group else float(group["pure_threshold_median"]), color=color, linestyle="--", linewidth=1.0, alpha=0.85)

    ax.set_xlabel("Combo rank by pure threshold")
    ax.set_ylabel(f"Pure p{int(percentile)} threshold")
    ax.set_title(f"Chained threshold groups across 84 combos (delta <= adjacent gap rule)")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.set_xlim(-0.8, len(pairs) - 0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_group_mix_percentiles(
    groups: Sequence[Dict[str, object]],
    percentile: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.6))
    palette = list(plt.cm.tab20.colors)
    labels: List[str] = []
    bar_values: List[float] = []
    scatter_x: List[float] = []
    scatter_y: List[float] = []
    scatter_colors: List[tuple] = []
    scatter_labels: List[str] = []

    for idx, group in enumerate(groups):
        labels.append(f"G{idx + 1}")
        bar_values.append(float(group["mix_keep_rate_summary"]["median"]) * 100.0)
        color = palette[idx % len(palette)]
        per_combo = list(group["per_combo"])
        for offset, row in enumerate(per_combo):
            jitter = 0.0 if len(per_combo) == 1 else (offset - (len(per_combo) - 1) / 2.0) * 0.08
            scatter_x.append(idx + jitter)
            scatter_y.append(float(row["mix_percentile_of_threshold"]))
            scatter_colors.append(color)
            scatter_labels.append(f'{row["combo_token"]}\n{row["combo_channels"]}')

    xs = np.arange(len(labels), dtype=np.int64)
    ax.bar(xs, bar_values, color="#D6D9E0", edgecolor="black", linewidth=0.6, zorder=1)
    ax.scatter(scatter_x, scatter_y, c=scatter_colors, edgecolor="black", linewidth=0.4, s=50, zorder=3)
    for x, y, label in zip(scatter_x, scatter_y, scatter_labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.4)

    ax.set_xticks(xs, labels)
    ax.set_xlabel("Chained threshold group")
    ax.set_ylabel("Mix percentile of fixed threshold")
    ax.set_title(f"Mix percentiles for chained pure-threshold groups (p{int(percentile)})")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Group combos by chained pure-threshold gaps and inspect group-level fixed thresholds on mix."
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
    parser.add_argument("--percentiles", type=float, nargs="+", default=[60.0, 70.0, 80.0])
    parser.add_argument("--max_delta", type=float, default=0.08)
    parser.add_argument("--max_group_span", type=float, default=0.2)
    parser.add_argument("--min_combo_count", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    combos = enumerate_combos()
    combo_tokens = [combo_token(combo) for combo in combos]
    percentiles = [float(p) for p in args.percentiles]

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
    pure_metric_map = aggregate_metrics_by_combo(pure_cache, combo_tokens)
    mix_metric_map = aggregate_metrics_by_combo(mix_cache, combo_tokens)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_rows: List[Dict[str, object]] = []
    for percentile in percentiles:
        threshold_by_combo = compute_combo_thresholds(pure_metric_map, combo_tokens, percentile)
        groups = chained_threshold_groups(
            threshold_by_combo=threshold_by_combo,
            max_delta=args.max_delta,
            max_group_span=args.max_group_span,
            min_combo_count=args.min_combo_count,
        )
        evaluated_groups = [
            evaluate_group_on_datasets(group, pure_metric_map=pure_metric_map, mix_metric_map=mix_metric_map)
            for group in groups
        ]
        plot_threshold_groups(
            threshold_by_combo=threshold_by_combo,
            groups=evaluated_groups,
            percentile=percentile,
            out_path=args.output_dir / f"pure_p{int(percentile)}_chained_threshold_groups",
        )
        plot_group_mix_percentiles(
            groups=evaluated_groups,
            percentile=percentile,
            out_path=args.output_dir / f"pure_p{int(percentile)}_mix_group_percentiles",
        )

        combo_threshold_rows = [
            {
                "combo_token": token,
                "combo_channels": combo_channels(token),
                "pure_threshold": float(threshold_by_combo[token]),
            }
            for token in sorted(threshold_by_combo.keys(), key=lambda item: (threshold_by_combo[item], item))
        ]
        result_rows.append(
            {
                "percentile": percentile,
                "combo_threshold_rows": combo_threshold_rows,
                "stable_groups": evaluated_groups,
            }
        )

    summary = {
        "metric_name": "L2-normalized patch metric",
        "description": (
            "Pure thresholds are computed per combo at fixed percentiles. "
            "After sorting thresholds, adjacent combos are chained into the same group "
            "when the next threshold differs by no more than max_delta and the "
            "resulting group span stays within max_group_span. "
            "Each group uses its pure-threshold median as a fixed threshold and is then evaluated on pure and mix."
        ),
        "group_rule": (
            "After sorting by pure threshold, adjacent thresholds with gap <= max_delta stay in the same group "
            "only if the full group's threshold span remains <= max_group_span."
        ),
        "num_combos": len(combos),
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "max_delta": float(args.max_delta),
        "max_group_span": float(args.max_group_span),
        "min_combo_count": int(args.min_combo_count),
        "percentile_rows": result_rows,
    }
    out_path = args.output_dir / "chained_threshold_group_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
