#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from analyze_chained_threshold_groups import combo_channels, compute_combo_thresholds
from search_sep_thresholds import (
    DEFAULT_PURE_DIR,
    aggregate_metrics_by_combo,
    cache_dataset_metrics,
    combo_token,
    enumerate_combos,
    sample_paths,
)


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/near_equal_threshold_group_results"
)


def find_near_equal_groups(
    threshold_by_combo: Dict[str, float],
    tolerance: float,
    min_group_size: int,
) -> List[Dict[str, object]]:
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    if min_group_size <= 1:
        raise ValueError("min_group_size must be > 1")

    pairs = sorted(
        [(token, float(value)) for token, value in threshold_by_combo.items()],
        key=lambda item: (item[1], item[0]),
    )
    groups: List[Dict[str, object]] = []
    n = len(pairs)
    start = 0
    while start < n:
        end = start
        while end + 1 < n and pairs[end + 1][1] - pairs[start][1] <= tolerance:
            end += 1
        size = end - start + 1
        if size >= min_group_size:
            selected = pairs[start : end + 1]
            tokens = [token for token, _ in selected]
            values = [value for _, value in selected]
            groups.append(
                {
                    "group_size": size,
                    "combo_tokens": tokens,
                    "combo_channels": [combo_channels(token) for token in tokens],
                    "threshold_values": values,
                    "threshold_min": float(values[0]),
                    "threshold_max": float(values[-1]),
                    "threshold_span": float(values[-1] - values[0]),
                }
            )
            start = end + 1
        else:
            start += 1
    groups.sort(key=lambda row: (-int(row["group_size"]), float(row["threshold_span"]), str(row["combo_tokens"][0])))
    return groups


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find groups of combos whose pure-data percentile thresholds are nearly identical."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--percentiles", type=float, nargs="+", default=[60.0, 70.0, 80.0])
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--min_group_size", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    combos = enumerate_combos()
    combo_tokens = [combo_token(combo) for combo in combos]
    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    if not pure_paths:
        raise ValueError(f"No .npy files found in pure_dir: {args.pure_dir}")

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
    pure_metric_map = aggregate_metrics_by_combo(pure_cache, combo_tokens)

    result_rows: List[Dict[str, object]] = []
    for percentile in [float(p) for p in args.percentiles]:
        threshold_by_combo = compute_combo_thresholds(pure_metric_map, combo_tokens, percentile)
        groups = find_near_equal_groups(
            threshold_by_combo=threshold_by_combo,
            tolerance=args.tolerance,
            min_group_size=args.min_group_size,
        )
        result_rows.append(
            {
                "percentile": percentile,
                "group_count": len(groups),
                "groups": groups,
            }
        )

    payload = {
        "description": "Groups of combos whose pure-data percentile thresholds lie within tolerance.",
        "num_pure_images": len(pure_paths),
        "tolerance": float(args.tolerance),
        "min_group_size": int(args.min_group_size),
        "percentile_rows": result_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "near_equal_threshold_groups.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to: {out_path}", flush=True)
    for row in result_rows:
        print(f"percentile={row['percentile']}: group_count={row['group_count']}", flush=True)


if __name__ == "__main__":
    main()
