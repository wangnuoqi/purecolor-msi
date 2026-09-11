#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from combo_pipeline_core import Stage1Config, Stage2Config
from combo_stage_pipeline import (
    load_combo_specs_from_selection_json,
    run_combo_pipeline,
    summarize_combo_result,
)

ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, sample_paths


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/results"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run per-combo stage1/stage2 pipeline using selected combo groups from "
            "min_mix_gap_selection.json. Stage1 uses L2+Q90(theta); stage2 uses DBSCAN."
        )
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--percentile", type=float, default=70.0)
    parser.add_argument("--group_size", type=int, required=True)
    parser.add_argument("--num_pure", type=int, default=0)
    parser.add_argument("--num_mix", type=int, default=0)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--dbscan_eps", type=float, default=0.0045)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument(
        "--coord_mode",
        choices=("sum_ratio", "l2_sum_ratio", "l2_mean"),
        default="sum_ratio",
        help="Stage2 feature coordinate mode. sum_ratio matches ratio-sw-msi-9-3-comb-norm.py.",
    )
    return parser


def _dataset_rows_for_paths(
    paths: List[Path],
    dataset_label: str,
    combo_specs,
    stage1_config: Stage1Config,
    stage2_config: Stage2Config,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in paths:
        cube = np.load(path)
        for combo_spec in combo_specs:
            result = run_combo_pipeline(
                cube=cube,
                combo_spec=combo_spec,
                stage1_config=stage1_config,
                stage2_config=stage2_config,
            )
            row = summarize_combo_result(result)
            row["image_name"] = path.name
            row["image_path"] = str(path)
            row["dataset"] = dataset_label
            rows.append(row)
    return rows


def _ensemble_rows(per_combo_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_image: Dict[str, List[Dict[str, object]]] = {}
    for row in per_combo_rows:
        by_image.setdefault(str(row["image_name"]), []).append(row)
    out: List[Dict[str, object]] = []
    for image_name in sorted(by_image):
        rows = by_image[image_name]
        pure_votes = sum(1 for row in rows if str(row["pred_label_stage2"]) == "pure")
        mix_votes = sum(1 for row in rows if str(row["pred_label_stage2"]) == "mix")
        pred = "pure" if pure_votes > mix_votes else "mix"
        out.append(
            {
                "image_name": image_name,
                "image_path": rows[0]["image_path"],
                "dataset": rows[0]["dataset"],
                "combo_count": len(rows),
                "pure_votes": pure_votes,
                "mix_votes": mix_votes,
                "pred_label_final": pred,
                "combo_predictions": {str(row["combo_token"]): str(row["pred_label_stage2"]) for row in rows},
            }
        )
    return out


def _write_csv(rows: List[Dict[str, object]], out_path: Path, fieldnames: List[str]) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> None:
    args = build_arg_parser().parse_args()
    combo_specs = load_combo_specs_from_selection_json(
        selection_json=args.selection_json,
        percentile=args.percentile,
        group_size=args.group_size,
    )
    stage1_config = Stage1Config(
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    stage2_config = Stage2Config(
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        image_pure_area_threshold=args.image_pure_area_threshold,
        coord_mode=args.coord_mode,
    )

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    if not pure_paths:
        raise ValueError(f"No .npy files found in pure_dir: {args.pure_dir}")
    if not mix_paths:
        raise ValueError(f"No .npy files found in mix_dir: {args.mix_dir}")

    per_combo_rows = _dataset_rows_for_paths(
        paths=pure_paths,
        dataset_label="pure",
        combo_specs=combo_specs,
        stage1_config=stage1_config,
        stage2_config=stage2_config,
    )
    per_combo_rows.extend(
        _dataset_rows_for_paths(
            paths=mix_paths,
            dataset_label="mix",
            combo_specs=combo_specs,
            stage1_config=stage1_config,
            stage2_config=stage2_config,
        )
    )
    ensemble_rows = _ensemble_rows(per_combo_rows)

    output_dir = args.output_dir / f"p{int(args.percentile)}" / f"size_{int(args.group_size)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "per_image_per_combo.json").write_text(
        json.dumps(per_combo_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "ensemble_summary.json").write_text(
        json.dumps(ensemble_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload = {
        "percentile": float(args.percentile),
        "group_size": int(args.group_size),
        "combo_specs": [
            {
                "combo_token": spec.combo_token,
                "combo_channels": list(spec.combo),
                "stage1_threshold": float(spec.stage1_threshold),
            }
            for spec in combo_specs
        ],
        "stage1_config": vars(stage1_config),
        "stage2_config": vars(stage2_config),
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
    }
    (output_dir / "pipeline_config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    _write_csv(
        per_combo_rows,
        output_dir / "per_image_per_combo.csv",
        fieldnames=[
            "image_name",
            "image_path",
            "dataset",
            "combo_token",
            "combo_channels",
            "stage1_threshold",
            "stage1_selected_patch_count",
            "stage2_clustered_patch_count",
            "pure_patch_ratio",
            "clustered_patch_ratio",
            "pure_area_ratio",
            "pred_label_stage2",
        ],
    )
    _write_csv(
        ensemble_rows,
        output_dir / "ensemble_summary.csv",
        fieldnames=[
            "image_name",
            "image_path",
            "dataset",
            "combo_count",
            "pure_votes",
            "mix_votes",
            "pred_label_final",
        ],
    )
    print(f"Saved combo stage pipeline outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
