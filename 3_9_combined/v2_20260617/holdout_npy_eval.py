#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from step1_npy_threshold_search import DEFAULT_NPY_DIR
from step2_npy_rgbcoord_accuracy_search import evaluate_cached_image
from step2_npy_rgbcoord_accuracy_search import build_image_cache
from step2_npy_rgbcoord_accuracy_search import load_metric_threshold


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_HOLDOUT_FILE_LIST_CSV = Path(
    "/mnt/d/nuoqi/Pure-Color/visualize_stage2_size3_p1_holdout_file_list_rgb_matched.csv"
)
DEFAULT_THRESHOLD_JSON = THIS_DIR / "step1result" / "threshold_search.json"
DEFAULT_STEP2_JSON = THIS_DIR / "step2result" / "step2_rgbcoord_accuracy_search.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "holdout result"


def load_step2_params(path: Path) -> tuple[float, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    best = obj["best_result"]
    return float(best["dbscan_eps"]), int(best["dbscan_min_samples"])


def load_holdout_file_list_paths(holdout_file_list_csv: Path, npy_dir: Path) -> List[Tuple[Path, str]]:
    paths: List[Tuple[Path, str]] = []
    missing: List[str] = []
    with holdout_file_list_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "file_name"}
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing columns in {holdout_file_list_csv}: {sorted(missing_columns)}")

        for row_idx, row in enumerate(reader, start=2):
            label = str(row["dataset"]).strip().lower()
            if label not in {"pure", "mix"}:
                raise ValueError(f"Unsupported dataset value at row {row_idx}: {row['dataset']!r}")
            file_name = Path(str(row["file_name"]).strip()).name
            path = npy_dir / file_name
            if not path.exists():
                missing.append(f"row {row_idx}: dataset={label}, file={file_name}")
                continue
            paths.append((path, label))

    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} holdout npy files. Examples: {missing[:10]}")
    if not paths:
        raise ValueError(f"No holdout samples found in {holdout_file_list_csv}")
    return paths


def classify_image_from_pure_area_ratio(pure_area_ratio: float, image_pure_area_threshold: float) -> str:
    return "pure" if pure_area_ratio >= image_pure_area_threshold else "mix"


def print_progress(current: int, total: int, image_name: str) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(f"[holdout] [{bar}] {current}/{total} ({percent:5.1f}%) {image_name}", end=end, flush=True)


def evaluate_holdout_paths(
    labeled_paths: Sequence[Tuple[Path, str]],
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    image_pure_area_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    total = len(labeled_paths)
    for idx, (image_path, gt_label) in enumerate(labeled_paths, start=1):
        cached = build_image_cache(
            [image_path],
            metric_threshold=metric_threshold,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )[0]
        result = evaluate_cached_image(
            cached,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
        )
        pred_label = classify_image_from_pure_area_ratio(
            pure_area_ratio=float(result["pure_area_ratio"]),
            image_pure_area_threshold=image_pure_area_threshold,
        )
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "gt_label": gt_label,
                "pred_label": pred_label,
                "is_correct": int(pred_label == gt_label),
                "pure_area_ratio": float(result["pure_area_ratio"]),
                "threshold_patch_count": int(result["threshold_patch_count"]),
                "clustered_patch_count": int(result["clustered_patch_count"]),
                "total_patch_count": int(result["total_patch_count"]),
            }
        )
        print_progress(idx, total, image_path.name)
    return rows


def summarize_rows(rows: Sequence[Dict[str, object]], gt_label: str | None = None) -> Dict[str, object]:
    if gt_label is None:
        selected = list(rows)
    else:
        selected = [row for row in rows if row["gt_label"] == gt_label]
    total = len(selected)
    correct = sum(int(row["is_correct"]) for row in selected)
    accuracy = float(correct / total) if total > 0 else 0.0
    return {
        "count": total,
        "correct": correct,
        "accuracy": accuracy,
    }


def write_rows_csv(rows: Sequence[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_name",
        "image_path",
        "gt_label",
        "pred_label",
        "is_correct",
        "pure_area_ratio",
        "threshold_patch_count",
        "clustered_patch_count",
        "total_patch_count",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_holdout_eval(
    holdout_file_list_csv: Path,
    npy_dir: Path,
    threshold_json: Path,
    step2_json: Path,
    output_dir: Path,
    image_pure_area_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Path:
    metric_threshold = load_metric_threshold(threshold_json)
    dbscan_eps, dbscan_min_samples = load_step2_params(step2_json)
    labeled_paths = load_holdout_file_list_paths(holdout_file_list_csv, npy_dir)
    rows = evaluate_holdout_paths(
        labeled_paths=labeled_paths,
        metric_threshold=metric_threshold,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        image_pure_area_threshold=image_pure_area_threshold,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )

    summary = {
        "holdout_file_list_csv": str(holdout_file_list_csv),
        "npy_dir": str(npy_dir),
        "threshold_json": str(threshold_json),
        "step2_json": str(step2_json),
        "metric_threshold": float(metric_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "holdout_pure": summarize_rows(rows, "pure"),
        "holdout_mix": summarize_rows(rows, "mix"),
        "holdout_overall": summarize_rows(rows, None),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "step1_step2_holdout_eval.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_rows_csv(rows, output_dir / "step1_step2_holdout_predictions.csv")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the fixed Step1 + Step2 NPY pipeline on the holdout CSV file list."
    )
    parser.add_argument("--holdout_file_list_csv", type=Path, default=DEFAULT_HOLDOUT_FILE_LIST_CSV)
    parser.add_argument("--npy_dir", type=Path, default=DEFAULT_NPY_DIR)
    parser.add_argument("--threshold_json", type=Path, default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument("--step2_json", type=Path, default=DEFAULT_STEP2_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--win_h", type=int, default=72)
    parser.add_argument("--win_w", type=int, default=72)
    parser.add_argument("--stride_h", type=int, default=36)
    parser.add_argument("--stride_w", type=int, default=36)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_holdout_eval(
        holdout_file_list_csv=args.holdout_file_list_csv,
        npy_dir=args.npy_dir,
        threshold_json=args.threshold_json,
        step2_json=args.step2_json,
        output_dir=args.output_dir,
        image_pure_area_threshold=args.image_pure_area_threshold,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    print(f"Saved holdout eval to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
