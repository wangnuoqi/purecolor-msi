#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np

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
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/near_equal_threshold_results"
)


def find_near_equal_pairs(
    threshold_by_combo: Dict[str, float],
    tolerance: float,
) -> List[Dict[str, object]]:
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    rows: List[Dict[str, object]] = []
    tokens = sorted(threshold_by_combo.keys())
    for combo_a, combo_b in itertools.combinations(tokens, 2):
        threshold_a = float(threshold_by_combo[combo_a])
        threshold_b = float(threshold_by_combo[combo_b])
        gap = abs(threshold_a - threshold_b)
        if gap > tolerance:
            continue
        rows.append(
            {
                "combo_a": combo_a,
                "combo_a_channels": combo_channels(combo_a),
                "threshold_a": threshold_a,
                "combo_b": combo_b,
                "combo_b_channels": combo_channels(combo_b),
                "threshold_b": threshold_b,
                "threshold_gap": gap,
            }
        )
    rows.sort(key=lambda row: (float(row["threshold_gap"]), str(row["combo_a"]), str(row["combo_b"])))
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find combo pairs whose pure-data percentile thresholds are nearly identical."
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
        pairs = find_near_equal_pairs(threshold_by_combo, tolerance=args.tolerance)
        result_rows.append(
            {
                "percentile": percentile,
                "pair_count": len(pairs),
                "pairs": pairs,
            }
        )

    payload = {
        "description": "Combo pairs whose pure-data percentile thresholds differ by no more than tolerance.",
        "num_pure_images": len(pure_paths),
        "tolerance": float(args.tolerance),
        "percentile_rows": result_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "near_equal_threshold_pairs.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to: {out_path}", flush=True)
    for row in result_rows:
        print(f"percentile={row['percentile']}: pair_count={row['pair_count']}", flush=True)


if __name__ == "__main__":
    main()
