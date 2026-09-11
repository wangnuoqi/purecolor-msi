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
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/fixed_threshold_group_results"
)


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


def build_histogram_edges(values: np.ndarray, bin_width: float) -> np.ndarray:
    if values.size == 0:
        return np.asarray([0.0, bin_width], dtype=np.float64)
    lo = float(np.min(values))
    hi = float(np.max(values))
    start = bin_width * np.floor(lo / bin_width)
    end = bin_width * np.ceil(hi / bin_width)
    if np.isclose(start, end):
        end = start + bin_width
    return np.arange(start, end + bin_width, bin_width, dtype=np.float64)


def dense_threshold_groups(
    threshold_by_combo: Dict[str, float],
    bin_width: float,
    min_combo_count: int,
) -> List[Dict[str, object]]:
    if min_combo_count <= 0:
        raise ValueError("min_combo_count must be > 0")
    pairs = sorted(
        [(token, float(value)) for token, value in threshold_by_combo.items()],
        key=lambda item: (item[1], item[0]),
    )
    groups_raw: List[List[Tuple[str, float]]] = [[pairs[0]]]
    for token, value in pairs[1:]:
        prev_value = groups_raw[-1][-1][1]
        if value - prev_value <= bin_width:
            groups_raw[-1].append((token, value))
        else:
            groups_raw.append([(token, value)])

    groups: List[Dict[str, object]] = []
    for selected_pairs in groups_raw:
        if len(selected_pairs) < min_combo_count:
            continue
        selected_tokens = [token for token, _ in selected_pairs]
        selected_thresholds = np.asarray([value for _, value in selected_pairs], dtype=np.float64)
        fixed_threshold = float(np.median(selected_thresholds))
        groups.append(
            {
                "bin_start": float(np.min(selected_thresholds)),
                "bin_end": float(np.max(selected_thresholds)),
                "combo_count": len(selected_tokens),
                "combo_tokens": selected_tokens,
                "pure_threshold_min": float(np.min(selected_thresholds)),
                "pure_threshold_max": float(np.max(selected_thresholds)),
                "pure_threshold_median": fixed_threshold,
                "pure_threshold_mean": float(np.mean(selected_thresholds)),
                "pure_threshold_std": float(np.std(selected_thresholds)),
            }
        )
    groups.sort(
        key=lambda row: (
            -int(row["combo_count"]),
            float(row["pure_threshold_std"]),
            float(row["pure_threshold_median"]),
        )
    )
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
    combo_tokens = list(group["combo_tokens"])

    per_combo: List[Dict[str, object]] = []
    pure_rates: List[float] = []
    mix_rates: List[float] = []
    for token in combo_tokens:
        pure_rate = empirical_keep_rate(pure_metric_map[token], fixed_threshold)
        mix_rate = empirical_keep_rate(mix_metric_map[token], fixed_threshold)
        pure_rates.append(pure_rate)
        mix_rates.append(mix_rate)
        per_combo.append(
            {
                "combo_token": token,
                "pure_threshold": float(group["pure_threshold_median"]),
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


def plot_threshold_histogram(
    threshold_by_combo: Dict[str, float],
    groups: Sequence[Dict[str, object]],
    percentile: float,
    out_path: Path,
    bin_width: float,
) -> None:
    values = np.asarray(list(threshold_by_combo.values()), dtype=np.float64)
    edges = build_histogram_edges(values, bin_width)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.hist(values, bins=edges, color="#0F4D92", alpha=0.7, edgecolor="black", linewidth=0.5)

    for group in groups:
        ax.axvspan(
            float(group["bin_start"]),
            float(group["bin_end"]),
            color="#B64342",
            alpha=0.18,
        )
        ax.axvline(
            float(group["fixed_threshold"]) if "fixed_threshold" in group else float(group["pure_threshold_median"]),
            color="#B64342",
            linestyle="--",
            linewidth=1.5,
        )

    ax.set_xlabel(f"Pure p{int(percentile)} threshold")
    ax.set_ylabel("Combo count")
    ax.set_title(f"Pure threshold histogram across 84 combos (p{int(percentile)})")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_group_mix_percentiles(
    groups: Sequence[Dict[str, object]],
    percentile: float,
    out_path: Path,
) -> None:
    labels = [f"G{idx+1}" for idx in range(len(groups))]
    values = [float(group["mix_keep_rate_summary"]["median"]) * 100.0 for group in groups]

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.bar(labels, values, color="#B64342", alpha=0.78, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Stable threshold group")
    ax.set_ylabel("Median mix percentile at fixed threshold")
    ax.set_title(f"Mix percentile summary for pure-derived stable groups (p{int(percentile)})")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find pure-threshold-stable combo groups and inspect their fixed-threshold behavior on mix."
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
    parser.add_argument("--bin_width", type=float, default=0.1)
    parser.add_argument("--min_combo_count", type=int, default=4)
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
        raw_groups = dense_threshold_groups(
            threshold_by_combo=threshold_by_combo,
            bin_width=args.bin_width,
            min_combo_count=args.min_combo_count,
        )
        evaluated_groups = [
            evaluate_group_on_datasets(group, pure_metric_map=pure_metric_map, mix_metric_map=mix_metric_map)
            for group in raw_groups
        ]

        plot_threshold_histogram(
            threshold_by_combo=threshold_by_combo,
            groups=evaluated_groups,
            percentile=percentile,
            out_path=args.output_dir / f"pure_p{int(percentile)}_threshold_hist",
            bin_width=args.bin_width,
        )
        plot_group_mix_percentiles(
            groups=evaluated_groups,
            percentile=percentile,
            out_path=args.output_dir / f"pure_p{int(percentile)}_mix_group_summary",
        )

        result_rows.append(
            {
                "percentile": percentile,
                "combo_thresholds": threshold_by_combo,
                "stable_groups": evaluated_groups,
            }
        )

    summary = {
        "metric_name": "L2-normalized patch metric",
        "description": (
            "Thresholds are first computed from pure data at fixed percentiles. "
            "Dense threshold regions across combos are treated as stable groups, "
            "then their fixed thresholds are evaluated on mix data."
        ),
        "num_combos": len(combos),
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "bin_width": float(args.bin_width),
        "min_combo_count": int(args.min_combo_count),
        "percentile_rows": result_rows,
    }
    out_path = args.output_dir / "fixed_threshold_group_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
