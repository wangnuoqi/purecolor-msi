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
    DEFAULT_MIX_DIR,
    aggregate_metrics_by_combo,
    cache_dataset_metrics,
    sample_paths,
)

DEFAULT_INPUT = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/percentile_rank_results/pure_p50_p90_percentile_rank_summary.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/mix_percentile_gap_hist_results"
)
DEFAULT_PERCENTILE = 80.0
DEFAULT_GROUP_SIZE = 3
DEFAULT_MIX_IMAGE_COUNT = 60
TITLE_FONT_SIZE = 16
LABEL_FONT_SIZE = 16
TICK_FONT_SIZE = 16
ANNOTATION_FONT_SIZE = 13
LINE_COLORS = ("#d62828", "#1d4ed8", "#f77f00", "#7b2cbf", "#0096c7", "#00a878")


def token_to_combo(token: str) -> Tuple[int, int, int]:
    digits = tuple(int(ch) for ch in str(token))
    if len(digits) != 3:
        raise ValueError(f"expected 3-channel combo token, got {token}")
    return digits


def extract_threshold_groups(
    payload: Dict[str, object],
    percentile: float,
    group_size: int,
) -> List[Dict[str, object]]:
    if "threshold_groups" not in payload:
        raise ValueError("input payload must contain threshold_groups")
    percentiles = [float(v) for v in payload.get("percentiles", [])]
    if percentiles and not any(np.isclose(v, percentile) for v in percentiles):
        raise ValueError(f"percentile={percentile} not found in payload percentiles")
    groups = [
        dict(group)
        for group in payload["threshold_groups"]
        if int(group.get("group_size", 0)) == int(group_size)
    ]
    if not groups:
        raise ValueError(f"group_size={group_size} not found in threshold_groups")
    return groups


def compute_mix_percentile_by_combo(
    groups: Sequence[Dict[str, object]],
    mix_dir: Path,
    num_mix: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    workers: int,
) -> Dict[str, float]:
    combo_tokens = sorted({token for group in groups for token in group["combo_tokens"]})
    combos = [token_to_combo(token) for token in combo_tokens]
    mix_paths = sample_paths(mix_dir, num_mix)
    if not mix_paths:
        raise ValueError(f"No .npy files found in mix_dir: {mix_dir}")
    mix_cache = cache_dataset_metrics(
        paths=mix_paths,
        combos=combos,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        workers=workers,
        label="mix",
    )
    metric_map = aggregate_metrics_by_combo(mix_cache, combo_tokens)
    out: Dict[str, float] = {}
    threshold_by_combo = {
        token: float(threshold)
        for group in groups
        for token, threshold in zip(group["combo_tokens"], group["threshold_values"])
    }
    for token in combo_tokens:
        values = np.asarray(metric_map[token], dtype=np.float64).reshape(-1)
        threshold = threshold_by_combo[token]
        out[token] = 100.0 * float(np.mean(values < threshold)) if values.size else 0.0
    return out


def build_point_rows(
    groups: Sequence[Dict[str, object]],
    mix_percentile_by_combo: Dict[str, float],
) -> List[Dict[str, object]]:
    rows = []
    for group_idx, group in enumerate(groups):
        combo_tokens = list(group["combo_tokens"])
        threshold_values = [float(v) for v in group["threshold_values"]]
        mix_values = [float(mix_percentile_by_combo[token]) for token in combo_tokens]
        min_mix = min(mix_values) if mix_values else 0.0
        for combo_token, threshold, mix_value in zip(combo_tokens, threshold_values, mix_values):
            rows.append(
                {
                    "group_index": group_idx,
                    "combo_token": combo_token,
                    "threshold": threshold,
                    "mix_percentile": mix_value,
                    "mix_gap": float(mix_value - min_mix),
                }
            )
    rows.sort(key=lambda row: (int(row["group_index"]), row["threshold"], row["combo_token"]))
    return rows


def plot_mix_gap_points(
    point_rows: Sequence[Dict[str, object]],
    out_path: Path,
    percentile: float,
    group_size: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f3f4f6")

    x_all = np.asarray([float(row["threshold"]) for row in point_rows], dtype=np.float64)
    y_all = np.asarray([float(row["mix_gap"]) for row in point_rows], dtype=np.float64)
    y_span = float(max(y_all.max() - y_all.min(), 1.0)) if y_all.size else 1.0
    x_span = float(max(x_all.max() - x_all.min(), 1e-6)) if x_all.size else 1.0

    group_ids = sorted({int(row["group_index"]) for row in point_rows})
    for group_idx in group_ids:
        group_rows = [row for row in point_rows if int(row["group_index"]) == group_idx]
        x = np.asarray([float(row["threshold"]) for row in group_rows], dtype=np.float64)
        y = np.asarray([float(row["mix_gap"]) for row in group_rows], dtype=np.float64)
        color = LINE_COLORS[group_idx % len(LINE_COLORS)]
        ax.plot(x, y, color=color, linewidth=2.0, marker="o", markersize=7, label=f"group {group_idx + 1}")
        for row in group_rows:
            ax.text(
                float(row["threshold"]) + 0.01 * x_span,
                float(row["mix_gap"]) + 0.04 * y_span,
                str(row["combo_token"]),
                fontsize=ANNOTATION_FONT_SIZE,
                color="#111827",
            )

    ax.set_xlabel("Threshold", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel("Mix percentile gap", fontsize=LABEL_FONT_SIZE)
    ax.set_title(f"p{int(percentile)} size{group_size} mix percentile gap", fontsize=TITLE_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color="#9ca3af")
    ax.legend(frameon=False, fontsize=TICK_FONT_SIZE - 2)
    for spine in ax.spines.values():
        spine.set_color("#94a3b8")
        spine.set_linewidth(1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def run_analysis(
    input_path: Path,
    output_dir: Path,
    percentile: float,
    group_size: int,
    mix_percentile_by_combo: Dict[str, float] | None = None,
    mix_dir: Path = DEFAULT_MIX_DIR,
    num_mix: int = DEFAULT_MIX_IMAGE_COUNT,
    win_h: int = 48,
    win_w: int = 48,
    stride_h: int = 24,
    stride_w: int = 24,
    workers: int = 1,
) -> Path:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    groups = extract_threshold_groups(payload, percentile=percentile, group_size=group_size)
    if mix_percentile_by_combo is None:
        mix_percentile_by_combo = compute_mix_percentile_by_combo(
            groups=groups,
            mix_dir=mix_dir,
            num_mix=num_mix,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
            workers=workers,
        )
    point_rows = build_point_rows(groups, mix_percentile_by_combo)

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_mix_gap_points(
        point_rows=point_rows,
        out_path=output_dir / f"p{int(percentile)}_size{group_size}_mix_gap_points",
        percentile=percentile,
        group_size=group_size,
    )

    out_payload = {
        "input_path": str(input_path),
        "percentile": float(percentile),
        "group_size": int(group_size),
        "threshold_groups": groups,
        "point_rows": point_rows,
    }
    out_path = output_dir / f"p{int(percentile)}_size{group_size}_mix_gap_points_summary.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot threshold-vs-mix-gap points for the selected percentile/group-size combo structure."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--percentile", type=float, default=DEFAULT_PERCENTILE)
    parser.add_argument("--group_size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--num_mix", type=int, default=DEFAULT_MIX_IMAGE_COUNT)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_analysis(
        input_path=args.input,
        output_dir=args.output_dir,
        percentile=args.percentile,
        group_size=args.group_size,
        mix_dir=args.mix_dir,
        num_mix=args.num_mix,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        workers=args.workers,
    )
    print(f"Saved results to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
