#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from feat_v9_total import process_single_image as process_v9_single_image


DEFAULT_V6_CSV = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/moduleV6_imp_eval_per_image.csv"
)
DEFAULT_V6_SUMMARY_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/moduleV6_imp_eval_summary.json"
)
DEFAULT_V9_INPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_9")


def _safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def _to_float(row: Dict[str, object], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value in (None, ""):
        return float(default)
    return float(value)


def _metrics_from_rows(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total = len(rows)
    correct = sum(int(row["is_correct"]) for row in rows)

    mix_rows = [row for row in rows if row["gt_label"] == "mix"]
    pure_rows = [row for row in rows if row["gt_label"] == "pure"]
    mix_correct = sum(int(row["is_correct"]) for row in mix_rows)
    pure_correct = sum(int(row["is_correct"]) for row in pure_rows)

    tp_mix = sum(int(row["gt_label"] == "mix" and row["pred_label"] == "mix") for row in rows)
    tn_mix = sum(int(row["gt_label"] == "pure" and row["pred_label"] == "pure") for row in rows)
    fp_mix = sum(int(row["gt_label"] == "pure" and row["pred_label"] == "mix") for row in rows)
    fn_mix = sum(int(row["gt_label"] == "mix" and row["pred_label"] == "pure") for row in rows)

    ratio_vals = np.asarray([_to_float(row, "union_area_ratio") for row in rows], dtype=np.float64)
    mix_ratio_vals = np.asarray([_to_float(row, "union_area_ratio") for row in mix_rows], dtype=np.float64)
    pure_ratio_vals = np.asarray([_to_float(row, "union_area_ratio") for row in pure_rows], dtype=np.float64)

    def _summary_stats(values: np.ndarray) -> Dict[str, float]:
        if values.size == 0:
            return {
                "mean": 0.0,
                "p10": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "min": 0.0,
                "max": 0.0,
            }
        return {
            "mean": float(np.mean(values)),
            "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return {
        "count_all": int(total),
        "count_mix": int(len(mix_rows)),
        "count_pure": int(len(pure_rows)),
        "accuracy_all": _safe_div(correct, total),
        "accuracy_mix": _safe_div(mix_correct, len(mix_rows)),
        "accuracy_pure": _safe_div(pure_correct, len(pure_rows)),
        "mix_precision": _safe_div(tp_mix, tp_mix + fp_mix),
        "mix_recall": _safe_div(tp_mix, tp_mix + fn_mix),
        "mix_f1": _safe_div(2 * tp_mix, 2 * tp_mix + fp_mix + fn_mix),
        "confusion_matrix": {
            "gt_mix_pred_mix": int(tp_mix),
            "gt_mix_pred_pure": int(fn_mix),
            "gt_pure_pred_mix": int(fp_mix),
            "gt_pure_pred_pure": int(tn_mix),
        },
        "union_area_ratio_stats": {
            "all": _summary_stats(ratio_vals),
            "mix": _summary_stats(mix_ratio_vals),
            "pure": _summary_stats(pure_ratio_vals),
        },
    }


def _value_stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(np.mean(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _load_v6_rows(v6_csv: Path) -> List[Dict[str, object]]:
    with v6_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows found in {v6_csv}")
    return [dict(row) for row in rows]


def _load_original_summary(summary_json: Path) -> Dict[str, object]:
    if not summary_json.exists():
        return {}
    with summary_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _pred_mix_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    return [dict(row) for row in rows if row.get("pred_label") == "mix"]


def _collect_subset_paths(rows: Sequence[Dict[str, object]], v9_input_dir: Path) -> List[Path]:
    paths: List[Path] = []
    missing: List[str] = []
    for row in rows:
        image_name = str(row["image_name"])
        image_path = v9_input_dir / image_name
        if image_path.exists() and image_path.is_file():
            paths.append(image_path)
        else:
            missing.append(image_name)

    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} files in {v9_input_dir}. Examples: {missing[:10]}"
        )
    return paths


def _run_v9_on_subset(
    image_paths: Sequence[Path],
    input_dir: Path,
    output_dir: Path,
    decision_threshold: float,
    gt_map: Dict[str, str],
) -> List[Dict[str, object]]:
    mask_output_dir = output_dir / "otsu_masks"
    rows: List[Dict[str, object]] = []

    for idx, image_path in enumerate(image_paths, start=1):
        feat = process_v9_single_image(
            image_path=image_path,
            input_dir=input_dir,
            mask_output_dir=mask_output_dir,
        )
        ratio = float(feat["white_area_ratio"])
        pred_label = "pure" if ratio >= decision_threshold else "mix"
        gt_label = gt_map[image_path.name]
        rows.append(
            {
                **feat,
                "gt_label": gt_label,
                "pred_label": pred_label,
                "is_correct": int(pred_label == gt_label),
                "decision_threshold": float(decision_threshold),
                "source_stage": "v9_on_v6_pred_mix",
            }
        )
        if idx % 100 == 0 or idx == len(image_paths):
            print(f"[v9 subset] processed {idx}/{len(image_paths)}")

    return rows


def _write_csv(rows: Sequence[Dict[str, object]], out_csv: Path, fieldnames: Sequence[str] | None = None) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_summary_txt(summary: Dict[str, object], out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    original = summary["original_metrics"]
    updated = summary["updated_metrics"]
    cm = updated["confusion_matrix"]
    lines = [
        "[ModuleV6+V9 Eval Summary]",
        f"count_all={updated['count_all']}",
        f"count_mix={updated['count_mix']}",
        f"count_pure={updated['count_pure']}",
        f"accuracy_all_before={original['accuracy_all']:.6f}",
        f"accuracy_all_after={updated['accuracy_all']:.6f}",
        f"accuracy_mix_before={original['accuracy_mix']:.6f}",
        f"accuracy_mix_after={updated['accuracy_mix']:.6f}",
        f"accuracy_pure_before={original['accuracy_pure']:.6f}",
        f"accuracy_pure_after={updated['accuracy_pure']:.6f}",
        f"mix_precision_after={updated['mix_precision']:.6f}",
        f"mix_recall_after={updated['mix_recall']:.6f}",
        f"mix_f1_after={updated['mix_f1']:.6f}",
        f"v6_pred_mix_count={summary['transitions']['v6_pred_mix_count']}",
        f"v9_pred_pure_within_v6_pred_mix={summary['transitions']['v9_pred_pure_within_v6_pred_mix']}",
        f"relabel_mix_to_pure={summary['transitions']['relabel_mix_to_pure']}",
        "[Updated Confusion Matrix]",
        f"gt_mix_pred_mix={cm['gt_mix_pred_mix']}",
        f"gt_mix_pred_pure={cm['gt_mix_pred_pure']}",
        f"gt_pure_pred_mix={cm['gt_pure_pred_mix']}",
        f"gt_pure_pred_pure={cm['gt_pure_pred_pure']}",
    ]
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read v6_imp evaluation results, re-check all v6 pred-mix samples on BLF images with "
            "feat_v9_total, flip the v6 prediction to pure when v9 predicts pure, then recompute "
            "the final evaluation summary."
        )
    )
    parser.add_argument("--v6_csv", type=Path, default=DEFAULT_V6_CSV)
    parser.add_argument("--v6_summary_json", type=Path, default=DEFAULT_V6_SUMMARY_JSON)
    parser.add_argument("--v9_input_dir", type=Path, default=DEFAULT_V9_INPUT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--v9_decision_threshold",
        type=float,
        default=0.20,
        help="V9 threshold: white_area_ratio < threshold => mix, otherwise pure.",
    )
    args = parser.parse_args()

    if not args.v6_csv.exists():
        raise FileNotFoundError(f"--v6_csv not found: {args.v6_csv}")
    if not args.v9_input_dir.is_dir():
        raise FileNotFoundError(f"--v9_input_dir not found: {args.v9_input_dir}")
    if not (0.0 <= args.v9_decision_threshold <= 1.0):
        raise ValueError("--v9_decision_threshold must be in [0, 1]")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    original_rows = _load_v6_rows(args.v6_csv)
    original_metrics = _metrics_from_rows(original_rows)
    original_summary = _load_original_summary(args.v6_summary_json)

    pred_mix_rows = _pred_mix_rows(original_rows)
    gt_map = {str(row["image_name"]): str(row["gt_label"]) for row in original_rows}
    subset_paths = _collect_subset_paths(pred_mix_rows, args.v9_input_dir)

    v9_subset_dir = args.output_dir / "v9_on_v6_pred_mix"
    v9_rows = _run_v9_on_subset(
        image_paths=subset_paths,
        input_dir=args.v9_input_dir,
        output_dir=v9_subset_dir,
        decision_threshold=args.v9_decision_threshold,
        gt_map=gt_map,
    )
    v9_pred_pure_names = {str(row["image_name"]) for row in v9_rows if row["pred_label"] == "pure"}

    updated_rows: List[Dict[str, object]] = []
    relabeled_count = 0
    for row in original_rows:
        updated = dict(row)
        image_name = str(updated["image_name"])
        original_pred_label = str(updated["pred_label"])
        updated["original_pred_label"] = original_pred_label
        updated["v9_checked"] = int(original_pred_label == "mix")
        updated["v9_recheck_pred_label"] = ""
        updated["relabelled_by_v9"] = 0

        if image_name in v9_pred_pure_names:
            updated["pred_label"] = "pure"
            updated["v9_recheck_pred_label"] = "pure"
            updated["relabelled_by_v9"] = 1
            relabeled_count += 1
        elif original_pred_label == "mix":
            updated["v9_recheck_pred_label"] = "mix"

        updated["is_correct"] = int(updated["pred_label"] == updated["gt_label"])
        updated_rows.append(updated)

    updated_metrics = _metrics_from_rows(updated_rows)

    transition_counts = {
        "v6_pred_mix_count": int(len(pred_mix_rows)),
        "v6_pred_pure_count": int(sum(row.get("pred_label") == "pure" for row in original_rows)),
        "v9_pred_pure_within_v6_pred_mix": int(len(v9_pred_pure_names)),
        "v9_pred_mix_within_v6_pred_mix": int(len(v9_rows) - len(v9_pred_pure_names)),
        "relabel_mix_to_pure": int(relabeled_count),
    }

    summary = {
        "stage_name": "v6_9",
        "description": (
            "Start from v6_imp predictions, re-check all v6 pred-mix samples on BLF images with v9, "
            "and flip to pure when v9 predicts pure."
        ),
        "input_artifacts": {
            "v6_csv": str(args.v6_csv),
            "v6_summary_json": str(args.v6_summary_json),
            "v9_input_dir": str(args.v9_input_dir),
        },
        "params": {
            "v9_decision_threshold": float(args.v9_decision_threshold),
        },
        "original_metrics": {
            **original_metrics,
            "decision_threshold": original_summary.get("decision_threshold"),
            "decision_metric": original_summary.get("decision_metric"),
        },
        "updated_metrics": {
            **updated_metrics,
            "decision_rule": (
                "keep v6 prediction unless v6 predicts mix and v9 predicts pure on testinput-blf"
            ),
        },
        "transitions": transition_counts,
        "artifacts": {
            "updated_per_image_csv": str(args.output_dir / "moduleV6_9_eval_per_image.csv"),
            "summary_json": str(args.output_dir / "moduleV6_9_eval_summary.json"),
            "summary_txt": str(args.output_dir / "moduleV6_9_eval_summary.txt"),
            "v9_subset_csv": str(v9_subset_dir / "moduleV9_on_v6_pred_mix_per_image.csv"),
            "v9_subset_summary_json": str(v9_subset_dir / "moduleV9_on_v6_pred_mix_summary.json"),
            "v9_subset_mask_dir": str(v9_subset_dir / "otsu_masks"),
            "selected_pred_mix_manifest_csv": str(args.output_dir / "v6_pred_mix_manifest.csv"),
        },
    }

    manifest_rows = [
        {
            "image_name": row["image_name"],
            "v6_image_path": row["image_path"],
            "blf_image_path": str(args.v9_input_dir / str(row["image_name"])),
            "gt_label": row["gt_label"],
            "v6_pred_label": row["pred_label"],
        }
        for row in pred_mix_rows
    ]

    v9_subset_summary = {
        **_metrics_from_rows(v9_rows),
        "decision_threshold": float(args.v9_decision_threshold),
        "decision_metric": "white_area_ratio",
        "input_dir": str(args.v9_input_dir),
        "count_input": int(len(v9_rows)),
        "count_pred_pure": int(len(v9_pred_pure_names)),
        "count_pred_mix": int(len(v9_rows) - len(v9_pred_pure_names)),
        "white_area_ratio_stats": _value_stats(
            [float(row["white_area_ratio"]) for row in v9_rows]
        ),
    }

    updated_csv = args.output_dir / "moduleV6_9_eval_per_image.csv"
    summary_json = args.output_dir / "moduleV6_9_eval_summary.json"
    summary_txt = args.output_dir / "moduleV6_9_eval_summary.txt"
    manifest_csv = args.output_dir / "v6_pred_mix_manifest.csv"
    v9_subset_csv = v9_subset_dir / "moduleV9_on_v6_pred_mix_per_image.csv"
    v9_subset_summary_json = v9_subset_dir / "moduleV9_on_v6_pred_mix_summary.json"

    _write_csv(manifest_rows, manifest_csv)
    _write_csv(v9_rows, v9_subset_csv)
    with v9_subset_summary_json.open("w", encoding="utf-8") as f:
        json.dump(v9_subset_summary, f, ensure_ascii=False, indent=2)

    final_fieldnames = [
        "image_name",
        "image_path",
        "gt_label",
        "pred_label",
        "is_correct",
        "original_pred_label",
        "v9_checked",
        "v9_recheck_pred_label",
        "relabelled_by_v9",
        "decision_threshold",
        "largest_union_cluster_area_ratio",
        "union_area_ratio",
        "union_count",
        "raw_largest_count_mean",
        "raw_largest_count_median",
        "refined_cluster_count_mean",
        "refined_cluster_count_median",
        "largest_count_mean",
        "largest_count_median",
        "total_patch_count",
        "dbscan_eps",
        "dbscan_min_samples",
        "refined_min_cluster_size",
        "component_max_diameter",
        "grid_size",
    ]
    _write_csv(updated_rows, updated_csv, fieldnames=final_fieldnames)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    _write_summary_txt(summary, summary_txt)

    print("[Done]")
    print(f"  original_accuracy_all={original_metrics['accuracy_all']:.6f}")
    print(f"  updated_accuracy_all={updated_metrics['accuracy_all']:.6f}")
    print(f"  relabel_mix_to_pure={relabeled_count}")
    print(f"  updated_per_image_csv={updated_csv}")
    print(f"  summary_json={summary_json}")
    print(f"  summary_txt={summary_txt}")
    print(f"  v9_subset_csv={v9_subset_csv}")
    print(f"  manifest_csv={manifest_csv}")


if __name__ == "__main__":
    main()
