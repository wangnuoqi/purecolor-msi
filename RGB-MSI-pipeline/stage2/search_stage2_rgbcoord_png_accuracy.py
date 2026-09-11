#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from search_stage2_rgbcoord_png import (
    DEFAULT_MIX_DIR,
    DEFAULT_PURE_DIR,
    DEFAULT_STAGE1_JSON,
    build_image_cache,
    evaluate_cached_image,
    load_l2_module,
    resolve_paths,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "results" / "stage2_rgbcoord_png_accuracy_search"
MIN_VALID_CLASS_ACCURACY = 0.5


def summarize_accuracy_search(
    pure_area_ratios: Sequence[float],
    mix_area_ratios: Sequence[float],
    image_pure_area_threshold: float,
) -> Dict[str, float]:
    pure_arr = np.asarray(pure_area_ratios, dtype=np.float64)
    mix_arr = np.asarray(mix_area_ratios, dtype=np.float64)
    if pure_arr.size == 0 or mix_arr.size == 0:
        raise ValueError("pure_area_ratios and mix_area_ratios must both be non-empty")

    pure_pred_is_pure = pure_arr >= image_pure_area_threshold
    mix_pred_is_mix = mix_arr < image_pure_area_threshold
    pure_correct = int(np.sum(pure_pred_is_pure))
    mix_correct = int(np.sum(mix_pred_is_mix))
    pure_total = int(pure_arr.size)
    mix_total = int(mix_arr.size)
    pure_accuracy = float(pure_correct / pure_total)
    mix_accuracy = float(mix_correct / mix_total)
    total = pure_total + mix_total

    return {
        "pure_accuracy": pure_accuracy,
        "mix_accuracy": mix_accuracy,
        "accuracy_sum": float(pure_accuracy + mix_accuracy),
        "overall_accuracy": float((pure_correct + mix_correct) / total),
        "meets_class_accuracy_constraint": bool(
            pure_accuracy > MIN_VALID_CLASS_ACCURACY and mix_accuracy > MIN_VALID_CLASS_ACCURACY
        ),
        "pure_correct": pure_correct,
        "pure_total": pure_total,
        "mix_correct": mix_correct,
        "mix_total": mix_total,
        "pure_area_ratio_mean": float(pure_arr.mean()),
        "mix_area_ratio_mean": float(mix_arr.mean()),
        "pure_area_ratio_median": float(np.median(pure_arr)),
        "mix_area_ratio_median": float(np.median(mix_arr)),
    }


def print_progress(current: int, total: int, eps: float, min_samples: int, score: float) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(
        f"[stage2-accuracy] [{bar}] {current}/{total} ({percent:5.1f}%) "
        f"eps={eps:.3f} min_samples={min_samples} accuracy_sum={score:.6f}",
        end=end,
        flush=True,
    )


def is_better_result(row: Dict[str, float], best_row: Dict[str, float] | None) -> bool:
    row_valid = bool(row.get("meets_class_accuracy_constraint", False))
    best_valid = bool(best_row.get("meets_class_accuracy_constraint", False)) if best_row is not None else False
    if not row_valid:
        return False
    if not best_valid:
        return True
    if best_row is None:
        return True
    keys = (
        "accuracy_sum",
        "overall_accuracy",
        "pure_accuracy",
        "mix_accuracy",
        "dbscan_eps",
    )
    for key in keys:
        left = float(row[key])
        right = float(best_row[key])
        if left > right:
            return True
        if left < right:
            return False
    return int(row["dbscan_min_samples"]) < int(best_row["dbscan_min_samples"])


def search_stage2_accuracy(
    pure_cache: Sequence[Dict[str, object]],
    mix_cache: Sequence[Dict[str, object]],
    metric_threshold: float,
    image_pure_area_threshold: float,
    eps_values: Sequence[float],
    min_samples_values: Sequence[int],
) -> tuple[List[Dict[str, float]], Dict[str, float] | None]:
    rows: List[Dict[str, float]] = []
    best_row: Dict[str, float] | None = None
    total_jobs = len(eps_values) * len(min_samples_values)
    job_idx = 0

    for eps in eps_values:
        for min_samples in min_samples_values:
            job_idx += 1
            pure_arr = np.asarray([evaluate_cached_image(cached, eps, min_samples) for cached in pure_cache], dtype=np.float64)
            mix_arr = np.asarray([evaluate_cached_image(cached, eps, min_samples) for cached in mix_cache], dtype=np.float64)
            summary = summarize_accuracy_search(
                pure_area_ratios=pure_arr,
                mix_area_ratios=mix_arr,
                image_pure_area_threshold=image_pure_area_threshold,
            )
            row: Dict[str, float] = {
                "dbscan_eps": float(eps),
                "dbscan_min_samples": int(min_samples),
                "metric_threshold": float(metric_threshold),
                "image_pure_area_threshold": float(image_pure_area_threshold),
                **summary,
            }
            rows.append(row)
            if is_better_result(row, best_row):
                best_row = row
            print_progress(job_idx, total_jobs, float(eps), int(min_samples), float(row["accuracy_sum"]))

    return rows, best_row


def write_results_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dbscan_eps",
        "dbscan_min_samples",
        "metric_threshold",
        "image_pure_area_threshold",
        "meets_class_accuracy_constraint",
        "accuracy_sum",
        "overall_accuracy",
        "pure_accuracy",
        "mix_accuracy",
        "pure_correct",
        "pure_total",
        "mix_correct",
        "mix_total",
        "pure_area_ratio_mean",
        "mix_area_ratio_mean",
        "pure_area_ratio_median",
        "mix_area_ratio_median",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    eps_values = sorted({float(row["dbscan_eps"]) for row in rows})
    ms_values = sorted({int(row["dbscan_min_samples"]) for row in rows})
    grid = np.zeros((len(ms_values), len(eps_values)), dtype=np.float64)
    eps_to_idx = {v: i for i, v in enumerate(eps_values)}
    ms_to_idx = {v: i for i, v in enumerate(ms_values)}
    for row in rows:
        grid[ms_to_idx[int(row["dbscan_min_samples"])], eps_to_idx[float(row["dbscan_eps"])]] = float(row["accuracy_sum"])

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=180)
    im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(eps_values)))
    ax.set_xticklabels([f"{v:.3f}" for v in eps_values], rotation=45, ha="right")
    ax.set_yticks(range(len(ms_values)))
    ax.set_yticklabels([str(v) for v in ms_values])
    ax.set_xlabel("DBSCAN eps")
    ax.set_ylabel("DBSCAN min_samples")
    ax.set_title("Stage2 RGB Coord Accuracy Search")
    fig.colorbar(im, ax=ax, label="accuracy_sum = pure_accuracy + mix_accuracy")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_stage2_accuracy_search(
    pure_dir: Path,
    mix_dir: Path,
    stage1_json: Path,
    output_dir: Path,
    image_pure_area_threshold: float,
    eps_min: float,
    eps_max: float,
    eps_step: float,
    min_samples_min: int,
    min_samples_max: int,
    min_samples_step: int,
) -> Path:
    stage1_payload = json.loads(stage1_json.read_text(encoding="utf-8"))
    if "threshold_search" in stage1_payload:
        metric_threshold = float(stage1_payload["threshold_search"]["best_threshold"]["threshold"])
    else:
        metric_threshold = float(stage1_payload["threshold_summary"]["threshold_value"])
    win_h = int(stage1_payload["win_h"])
    win_w = int(stage1_payload["win_w"])
    stride_h = int(stage1_payload["stride_h"])
    stride_w = int(stage1_payload["stride_w"])
    pure_paths = resolve_paths(pure_dir, stage1_payload["selected_pure_images"])
    mix_paths = resolve_paths(mix_dir, stage1_payload["selected_mix_images"])

    mod = load_l2_module()
    print("[cache] building pure image cache", flush=True)
    pure_cache = build_image_cache(mod, pure_paths, metric_threshold, win_h, win_w, stride_h, stride_w)
    print("[cache] building mix image cache", flush=True)
    mix_cache = build_image_cache(mod, mix_paths, metric_threshold, win_h, win_w, stride_h, stride_w)

    eps_values = np.arange(eps_min, eps_max + 1e-12, eps_step, dtype=np.float64)
    min_samples_values = list(range(min_samples_min, min_samples_max + 1, min_samples_step))
    rows, best_row = search_stage2_accuracy(
        pure_cache=pure_cache,
        mix_cache=mix_cache,
        metric_threshold=metric_threshold,
        image_pure_area_threshold=image_pure_area_threshold,
        eps_values=eps_values,
        min_samples_values=min_samples_values,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "stage1_json": str(stage1_json),
        "feature_key": "rgb_coord",
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "score_rule": "maximize pure_accuracy + mix_accuracy on selected train images",
        "valid_result_rule": (
            f"pure_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f} and "
            f"mix_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f}"
        ),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "eps_min": float(eps_min),
        "eps_max": float(eps_max),
        "eps_step": float(eps_step),
        "min_samples_min": int(min_samples_min),
        "min_samples_max": int(min_samples_max),
        "min_samples_step": int(min_samples_step),
        "valid_result_found": best_row is not None,
        "best_result": best_row,
    }
    json_path = output_dir / "stage2_rgbcoord_png_accuracy_search.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_results_csv(rows, output_dir / "stage2_rgbcoord_png_accuracy_search.csv")
    plot_results(rows, output_dir / "stage2_rgbcoord_png_accuracy_search_heatmap.png")
    if best_row is None:
        raise ValueError(
            f"No valid Stage2 parameter set found: require pure_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f} "
            f"and mix_accuracy > {MIN_VALID_CLASS_ACCURACY:.1f}. Saved all searched rows to: {json_path}"
        )
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search Stage2 RGB-coord DBSCAN params by maximizing pure_accuracy + mix_accuracy on PNG train data."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--stage1_json", type=Path, default=DEFAULT_STAGE1_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--eps_min", type=float, default=0.001)
    parser.add_argument("--eps_max", type=float, default=0.02)
    parser.add_argument("--eps_step", type=float, default=0.001)
    parser.add_argument("--min_samples_min", type=int, default=2)
    parser.add_argument("--min_samples_max", type=int, default=10)
    parser.add_argument("--min_samples_step", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_stage2_accuracy_search(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        stage1_json=args.stage1_json,
        output_dir=args.output_dir,
        image_pure_area_threshold=args.image_pure_area_threshold,
        eps_min=args.eps_min,
        eps_max=args.eps_max,
        eps_step=args.eps_step,
        min_samples_min=args.min_samples_min,
        min_samples_max=args.min_samples_max,
        min_samples_step=args.min_samples_step,
    )
    print(f"Saved stage2 accuracy search to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
