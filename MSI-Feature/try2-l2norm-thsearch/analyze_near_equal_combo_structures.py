#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from analyze_chained_threshold_groups import combo_channels, compute_combo_thresholds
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
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/near_equal_combo_structure_results"
)


def enumerate_near_equal_structures(
    threshold_by_combo: Dict[str, float],
    tolerance: float,
    min_group_size: int,
    max_group_size: int,
) -> List[Dict[str, object]]:
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    if min_group_size < 2:
        raise ValueError("min_group_size must be >= 2")
    if max_group_size < min_group_size:
        raise ValueError("max_group_size must be >= min_group_size")

    pairs = sorted(
        [(token, float(value)) for token, value in threshold_by_combo.items()],
        key=lambda item: (item[1], item[0]),
    )
    rows: List[Dict[str, object]] = []
    seen = set()
    n = len(pairs)
    for start in range(n):
        for size in range(min_group_size, max_group_size + 1):
            end = start + size - 1
            if end >= n:
                break
            lo = pairs[start][1]
            hi = pairs[end][1]
            if hi - lo > tolerance:
                break
            selected = pairs[start : end + 1]
            tokens = tuple(token for token, _ in selected)
            if tokens in seen:
                continue
            seen.add(tokens)
            values = [value for _, value in selected]
            rows.append(
                {
                    "group_size": size,
                    "combo_tokens": list(tokens),
                    "combo_channels": [combo_channels(token) for token in tokens],
                    "threshold_values": values,
                    "threshold_min": float(values[0]),
                    "threshold_max": float(values[-1]),
                    "threshold_span": float(values[-1] - values[0]),
                }
            )
    rows.sort(key=lambda row: (-int(row["group_size"]), float(row["threshold_span"]), str(row["combo_tokens"][0])))
    return rows


def summarize_percentiles(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def attach_mix_percentiles(
    structures: Sequence[Dict[str, object]],
    mix_metric_map: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for row in structures:
        per_combo = []
        mix_percentiles = []
        for token, channels, threshold in zip(row["combo_tokens"], row["combo_channels"], row["threshold_values"]):
            values = np.asarray(mix_metric_map[token], dtype=np.float64).reshape(-1)
            mix_percentile = 100.0 * float(np.mean(values < float(threshold))) if values.size else 0.0
            mix_percentiles.append(mix_percentile)
            per_combo.append(
                {
                    "combo_token": token,
                    "combo_channels": channels,
                    "threshold": float(threshold),
                    "mix_percentile_of_threshold": mix_percentile,
                }
            )
        merged = dict(row)
        merged["per_combo"] = per_combo
        merged["mix_percentile_summary"] = summarize_percentiles(mix_percentiles)
        out.append(merged)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enumerate near-equal combo threshold structures and report their mix percentiles."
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
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--min_group_size", type=int, default=2)
    parser.add_argument("--max_group_size", type=int, default=6)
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
    pure_metric_map = aggregate_metrics_by_combo(pure_cache, combo_tokens)
    mix_metric_map = aggregate_metrics_by_combo(mix_cache, combo_tokens)

    percentile_rows: List[Dict[str, object]] = []
    for percentile in [float(p) for p in args.percentiles]:
        threshold_by_combo = compute_combo_thresholds(pure_metric_map, combo_tokens, percentile)
        structures = enumerate_near_equal_structures(
            threshold_by_combo=threshold_by_combo,
            tolerance=args.tolerance,
            min_group_size=args.min_group_size,
            max_group_size=args.max_group_size,
        )
        enriched = attach_mix_percentiles(structures, mix_metric_map)
        size_counts: Dict[str, int] = {}
        for row in enriched:
            key = str(row["group_size"])
            size_counts[key] = size_counts.get(key, 0) + 1
        percentile_rows.append(
            {
                "percentile": percentile,
                "structure_count": len(enriched),
                "size_counts": size_counts,
                "structures": enriched,
            }
        )

    payload = {
        "description": (
            "Enumerated near-equal combo structures whose pure-data percentile thresholds lie within tolerance. "
            "Each combo keeps its own threshold and reports where that threshold falls in mix."
        ),
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
        "tolerance": float(args.tolerance),
        "min_group_size": int(args.min_group_size),
        "max_group_size": int(args.max_group_size),
        "percentile_rows": percentile_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "near_equal_combo_structures.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to: {out_path}", flush=True)
    for row in percentile_rows:
        print(
            f"percentile={row['percentile']}: structure_count={row['structure_count']} size_counts={row['size_counts']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
