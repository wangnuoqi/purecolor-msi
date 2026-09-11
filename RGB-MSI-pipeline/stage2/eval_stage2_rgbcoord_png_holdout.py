#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

from search_stage2_rgbcoord_png import (
    build_image_cache,
    evaluate_cached_image,
    load_l2_module,
    read_rgb_image,
)


DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/data/purecolor_new_blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/data/mixcolor_new_blf")
DEFAULT_STAGE1_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage1/results/stage1_rgb_png_threshold_search/stage1_qtheta90_threshold_search_results.json"
)
DEFAULT_STAGE2_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage2/results/stage2_rgbcoord_png_search/stage2_rgbcoord_png_search.json"
)
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage2/results/stage2_rgbcoord_png_holdout_eval")
IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_images(path: Path) -> List[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {path}")
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_SUFFIXES])


def split_holdout_paths(paths: Sequence[Path], training_names: set[str]) -> List[Path]:
    return [p for p in paths if p.name not in training_names]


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
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_holdout_eval(
    pure_dir: Path,
    mix_dir: Path,
    stage1_json: Path,
    stage2_json: Path,
    output_dir: Path,
    image_pure_area_threshold: float,
) -> Path:
    stage1_payload = json.loads(stage1_json.read_text(encoding="utf-8"))
    stage2_payload = json.loads(stage2_json.read_text(encoding="utf-8"))

    metric_threshold = float(stage1_payload["threshold_search"]["best_threshold"]["threshold"])
    win_h = int(stage1_payload["win_h"])
    win_w = int(stage1_payload["win_w"])
    stride_h = int(stage1_payload["stride_h"])
    stride_w = int(stage1_payload["stride_w"])
    dbscan_eps = float(stage2_payload["best_result"]["dbscan_eps"])
    dbscan_min_samples = int(stage2_payload["best_result"]["dbscan_min_samples"])

    pure_train_names = set(stage1_payload["selected_pure_images"])
    mix_train_names = set(stage1_payload["selected_mix_images"])
    pure_holdout = split_holdout_paths(collect_images(pure_dir), pure_train_names)
    mix_holdout = split_holdout_paths(collect_images(mix_dir), mix_train_names)
    total_count = len(pure_holdout) + len(mix_holdout)

    mod = load_l2_module()
    pure_cache = build_image_cache(mod, pure_holdout, metric_threshold, win_h, win_w, stride_h, stride_w)
    mix_cache = build_image_cache(mod, mix_holdout, metric_threshold, win_h, win_w, stride_h, stride_w)

    rows: List[Dict[str, object]] = []
    current = 0
    for image_path, cached in zip(pure_holdout, pure_cache):
        pure_area_ratio = evaluate_cached_image(cached, dbscan_eps, dbscan_min_samples)
        pred_label = classify_image_from_pure_area_ratio(pure_area_ratio, image_pure_area_threshold)
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "gt_label": "pure",
                "pred_label": pred_label,
                "is_correct": int(pred_label == "pure"),
                "pure_area_ratio": float(pure_area_ratio),
            }
        )
        current += 1
        print_progress(current, total_count, image_path.name)

    for image_path, cached in zip(mix_holdout, mix_cache):
        pure_area_ratio = evaluate_cached_image(cached, dbscan_eps, dbscan_min_samples)
        pred_label = classify_image_from_pure_area_ratio(pure_area_ratio, image_pure_area_threshold)
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "gt_label": "mix",
                "pred_label": pred_label,
                "is_correct": int(pred_label == "mix"),
                "pure_area_ratio": float(pure_area_ratio),
            }
        )
        current += 1
        print_progress(current, total_count, image_path.name)

    summary = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "stage1_json": str(stage1_json),
        "stage2_json": str(stage2_json),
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
    json_path = output_dir / "stage2_rgbcoord_png_holdout_eval.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_rows_csv(rows, output_dir / "stage2_rgbcoord_png_holdout_predictions.csv")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the fixed PNG Step1 + Step2 pipeline on holdout images not used for training."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--stage1_json", type=Path, default=DEFAULT_STAGE1_JSON)
    parser.add_argument("--stage2_json", type=Path, default=DEFAULT_STAGE2_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_holdout_eval(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        stage1_json=args.stage1_json,
        stage2_json=args.stage2_json,
        output_dir=args.output_dir,
        image_pure_area_threshold=args.image_pure_area_threshold,
    )
    print(f"Saved holdout eval to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
