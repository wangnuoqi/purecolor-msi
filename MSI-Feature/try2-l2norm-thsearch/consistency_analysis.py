#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set
import math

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
    cache_dataset_metrics,
    combo_token,
    enumerate_combos,
    sample_paths,
)


DEFAULT_SEARCH_RESULTS = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-thsearch/results/sep_threshold_search_results.json")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-thsearch/consistency_results")


def threshold_map_from_rows(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in rows:
        if not row.get("has_valid_threshold"):
            continue
        token = str(row["combo_token"])
        threshold = row.get("best_threshold")
        if threshold is None:
            continue
        out[token] = float(threshold)
    return out


def selected_patch_sets(
    cache: Dict[str, Dict[str, np.ndarray]],
    threshold_by_combo: Dict[str, float],
) -> Dict[str, Dict[str, Set[int]]]:
    out: Dict[str, Dict[str, Set[int]]] = {}
    for image_name, per_combo in cache.items():
        per_image: Dict[str, Set[int]] = {}
        for token, threshold in threshold_by_combo.items():
            metrics = per_combo[token]
            idx = np.where(metrics < threshold)[0]
            per_image[token] = {int(v) for v in idx.tolist()}
        out[image_name] = per_image
    return out


def patch_count_by_image(cache: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for image_name, per_combo in cache.items():
        first = next(iter(per_combo.values()))
        out[image_name] = int(first.size)
    return out


def summarize_ratios(values: Sequence[float]) -> Dict[str, float]:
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


def intersection_ratio_per_image(
    selected_sets: Dict[str, Dict[str, Set[int]]],
    combo_tokens: Sequence[str],
    patch_counts: Dict[str, int],
    min_combo_fraction: float = 1.0,
) -> Dict[str, object]:
    per_image: Dict[str, Dict[str, float | int]] = {}
    ratios: List[float] = []
    for image_name, per_combo in selected_sets.items():
        intersection = consensus_patch_ids(per_combo, combo_tokens, min_combo_fraction=min_combo_fraction)
        patch_count = int(patch_counts[image_name])
        ratio = float(len(intersection) / patch_count) if patch_count > 0 else 0.0
        per_image[image_name] = {
            "intersection_count": int(len(intersection)),
            "patch_count": patch_count,
            "intersection_ratio": ratio,
        }
        ratios.append(ratio)
    return {
        "per_image": per_image,
        "summary": summarize_ratios(ratios),
    }


def consensus_patch_ids(
    selected_sets_for_image: Dict[str, Set[int]],
    combo_tokens: Sequence[str],
    min_combo_fraction: float = 1.0,
) -> Set[int]:
    if not combo_tokens:
        return set()
    if not (0.0 < min_combo_fraction <= 1.0):
        raise ValueError("min_combo_fraction must be in (0, 1].")
    min_votes = int(math.ceil(len(combo_tokens) * min_combo_fraction))
    vote_count: Dict[int, int] = {}
    for token in combo_tokens:
        for patch_id in selected_sets_for_image[token]:
            vote_count[int(patch_id)] = vote_count.get(int(patch_id), 0) + 1
    return {patch_id for patch_id, count in vote_count.items() if count >= min_votes}


def plot_histogram_comparison(
    top_ratios: Sequence[float],
    all_ratios: Sequence[float],
    dataset_label: str,
    out_path: Path,
) -> None:
    bins = np.linspace(0.0, 1.0, 21)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(all_ratios, bins=bins, alpha=0.55, color="#B64342", edgecolor="black", linewidth=0.5, label="All valid combos")
    ax.hist(top_ratios, bins=bins, alpha=0.55, color="#0F4D92", edgecolor="black", linewidth=0.5, label="Top 1/3 combos")
    ax.set_xlabel("Pure patch consistency ratio")
    ax.set_ylabel("Image count")
    ax.set_title(f"{dataset_label}: consistency ratio histogram")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def ratios_from_result(result: Dict[str, object]) -> List[float]:
    return [float(row["intersection_ratio"]) for row in result["per_image"].values()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze pure patch consistency under per-combo best thresholds.")
    parser.add_argument("--search_results", type=Path, default=DEFAULT_SEARCH_RESULTS)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--num_mix", type=int, default=60)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min_combo_fraction", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    payload = json.loads(args.search_results.read_text(encoding="utf-8"))
    top_rows = payload["selected_combo_rows"]
    all_rows = payload["all_combo_rows"]

    top_thresholds = threshold_map_from_rows(top_rows)
    all_thresholds = threshold_map_from_rows(all_rows)
    if not top_thresholds:
        raise ValueError("No valid thresholds found in selected_combo_rows.")
    if not all_thresholds:
        raise ValueError("No valid thresholds found in all_combo_rows.")

    combos = enumerate_combos()
    combo_lookup = {combo_token(combo): combo for combo in combos}
    required_tokens = set(all_thresholds.keys())
    missing_tokens = sorted(required_tokens - set(combo_lookup.keys()))
    if missing_tokens:
        raise ValueError(f"Combos missing from enumerate_combos: {missing_tokens[:5]}")
    combos_to_cache = [combo_lookup[token] for token in sorted(required_tokens)]

    win_h = int(payload["win_h"])
    win_w = int(payload["win_w"])
    stride_h = int(payload["stride_h"])
    stride_w = int(payload["stride_w"])

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)

    pure_cache = cache_dataset_metrics(
        paths=pure_paths,
        combos=combos_to_cache,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        workers=args.workers,
        label="pure",
    )
    mix_cache = cache_dataset_metrics(
        paths=mix_paths,
        combos=combos_to_cache,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        workers=args.workers,
        label="mix",
    )

    pure_patch_counts = patch_count_by_image(pure_cache)
    mix_patch_counts = patch_count_by_image(mix_cache)

    pure_top_selected = selected_patch_sets(pure_cache, top_thresholds)
    pure_all_selected = selected_patch_sets(pure_cache, all_thresholds)
    mix_top_selected = selected_patch_sets(mix_cache, top_thresholds)
    mix_all_selected = selected_patch_sets(mix_cache, all_thresholds)

    pure_top_result = intersection_ratio_per_image(pure_top_selected, list(top_thresholds.keys()), pure_patch_counts)
    pure_all_result = intersection_ratio_per_image(
        pure_all_selected,
        list(all_thresholds.keys()),
        pure_patch_counts,
        min_combo_fraction=args.min_combo_fraction,
    )
    mix_top_result = intersection_ratio_per_image(
        mix_top_selected,
        list(top_thresholds.keys()),
        mix_patch_counts,
        min_combo_fraction=args.min_combo_fraction,
    )
    mix_all_result = intersection_ratio_per_image(
        mix_all_selected,
        list(all_thresholds.keys()),
        mix_patch_counts,
        min_combo_fraction=args.min_combo_fraction,
    )
    pure_top_result = intersection_ratio_per_image(
        pure_top_selected,
        list(top_thresholds.keys()),
        pure_patch_counts,
        min_combo_fraction=args.min_combo_fraction,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_histogram_comparison(
        top_ratios=ratios_from_result(pure_top_result),
        all_ratios=ratios_from_result(pure_all_result),
        dataset_label="Pure dataset",
        out_path=args.output_dir / "pure_consistency_hist",
    )
    plot_histogram_comparison(
        top_ratios=ratios_from_result(mix_top_result),
        all_ratios=ratios_from_result(mix_all_result),
        dataset_label="Mix dataset",
        out_path=args.output_dir / "mix_consistency_hist",
    )

    output = {
        "definition": "Consistency ratio = intersection patch count across combos / total patch count per image",
        "search_results": str(args.search_results),
        "min_combo_fraction": float(args.min_combo_fraction),
        "top_1_3_combo_count": len(top_thresholds),
        "all_valid_combo_count": len(all_thresholds),
        "pure_dataset": {
            "top_1_3": pure_top_result,
            "all_valid": pure_all_result,
        },
        "mix_dataset": {
            "top_1_3": mix_top_result,
            "all_valid": mix_all_result,
        },
    }
    out_json = args.output_dir / "consistency_summary.json"
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
