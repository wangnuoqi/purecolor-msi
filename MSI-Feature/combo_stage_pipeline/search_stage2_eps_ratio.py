#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, List, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from combo_pipeline_core import Stage1Config, Stage2Config  # noqa: E402
from combo_stage_pipeline import load_combo_specs_from_selection_json, run_combo_pipeline  # noqa: E402
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, sample_paths  # noqa: E402


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/stage2_eps_ratio_search_results"
)
DEFAULT_RECORDS_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/search_records"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Search DBSCAN eps and min_samples for stage2. "
            "Score = (Pure ratio >= threshold) + (Mix ratio < threshold)."
        )
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--records_dir", type=Path, default=DEFAULT_RECORDS_DIR)
    parser.add_argument("--percentile", type=float, default=70.0)
    parser.add_argument("--group_size", type=int, default=3)
    parser.add_argument("--num_pure", type=int, default=50)
    parser.add_argument("--num_mix", type=int, default=50)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--eps_start", type=float, default=0.001)
    parser.add_argument("--eps_stop", type=float, default=0.020)
    parser.add_argument("--eps_step", type=float, default=0.001)
    parser.add_argument("--min_samples_start", type=int, default=2)
    parser.add_argument("--min_samples_stop", type=int, default=6)
    parser.add_argument("--coord_mode", choices=("sum_ratio", "l2_sum_ratio", "l2_mean"), default="sum_ratio")
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    return parser


def _stat_row(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": float(len(vals)),
        "mean": float(mean(vals)),
        "median": float(median(vals)),
        "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def summarize_candidate(
    combo_token: str,
    eps: float,
    min_samples: int,
    pure_area_ratios: Sequence[float],
    mix_area_ratios: Sequence[float],
    threshold: float,
) -> Dict[str, object]:
    pure_vals = [float(v) for v in pure_area_ratios]
    mix_vals = [float(v) for v in mix_area_ratios]

    pure_mean = float(mean(pure_vals)) if pure_vals else 0.0
    mix_mean = float(mean(mix_vals)) if mix_vals else 0.0

    pure_pass_rate = sum(1 for v in pure_vals if v >= threshold) / len(pure_vals) if pure_vals else 0.0
    mix_pass_rate = sum(1 for v in mix_vals if v >= threshold) / len(mix_vals) if mix_vals else 0.0
    mix_reject_rate = 1.0 - mix_pass_rate
    pass_gap = pure_pass_rate - mix_pass_rate
    score = pure_pass_rate + mix_reject_rate

    return {
        "combo_token": combo_token,
        "eps": float(eps),
        "min_samples": int(min_samples),
        "pure_area_ratio_values": pure_vals,
        "mix_area_ratio_values": mix_vals,
        "pure_area_stats": _stat_row(pure_vals),
        "mix_area_stats": _stat_row(mix_vals),
        "pure_mean_area_ratio": pure_mean,
        "mix_mean_area_ratio": mix_mean,
        "mean_gap": float(pure_mean - mix_mean),
        "pure_pass_rate": float(pure_pass_rate),
        "mix_pass_rate": float(mix_pass_rate),
        "mix_reject_rate": float(mix_reject_rate),
        "pass_gap": float(pass_gap),
        "score": float(score),
    }


def select_best_eps(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("No epsilon candidates provided.")

    def key(row: Dict[str, object]):
        return (
            float(row["pass_gap"]),             # 1. Primary: higher pure pass rate and lower mix pass rate
            float(row["pure_pass_rate"]),       # 2. Prefer higher pure pass rate
            -float(row["mix_pass_rate"]),       # 3. Prefer lower mix pass rate
            float(row["mean_gap"]),             # 4. Tie-breaker: fallback to area-mean separation
            float(row["pure_mean_area_ratio"]), # 5. Prefer higher pure mean area ratio
            -float(row["mix_mean_area_ratio"]), # 6. Prefer lower mix mean area ratio
            -float(row["min_samples"]),         # 7. Prefer smaller min_samples
            -float(row["eps"]),                 # 8. Prefer smaller eps
        )

    return max(rows, key=key)


def build_eps_grid(start: float, stop: float, step: float) -> np.ndarray:
    if start <= 0 or stop <= 0 or step <= 0:
        raise ValueError("eps_start, eps_stop, and eps_step must be > 0")
    if stop < start:
        raise ValueError("eps_stop must be >= eps_start")
    count = int(round((stop - start) / step)) + 1
    grid = np.asarray([start + idx * step for idx in range(count)], dtype=np.float64)
    grid[-1] = float(stop)
    return grid


def build_min_samples_grid(start: int, stop: int) -> List[int]:
    if start <= 0 or stop <= 0:
        raise ValueError("min_samples_start and min_samples_stop must be > 0")
    if stop < start:
        raise ValueError("min_samples_stop must be >= min_samples_start")
    return list(range(int(start), int(stop) + 1))


def _evaluate_combo_eps_grid(
    datasets: Sequence[tuple[str, Sequence[Path]]],
    combo_spec,
    stage1_config: Stage1Config,
    eps_grid: np.ndarray,
    min_samples_grid: Sequence[int],
    coord_mode: str,
    image_pure_area_threshold: float,
    combo_index: int,
    total_combos: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    total_candidates = len(min_samples_grid) * len(eps_grid)
    candidate_idx = 0
    combo_start = time.time()
    for min_samples in min_samples_grid:
        for eps in eps_grid:
            candidate_idx += 1
            pure_area_ratios: List[float] = []
            mix_area_ratios: List[float] = []
            per_image_rows: List[Dict[str, object]] = []
            print(
                f"[search] combo {combo_index}/{total_combos} {combo_spec.combo_token} | candidate {candidate_idx}/{total_candidates} | min_samples={min_samples} eps={eps:.4f}",
                flush=True,
            )
            for dataset_label, paths in datasets:
                for path in paths:
                    cube = np.load(path)
                    result = run_combo_pipeline(
                        cube=cube,
                        combo_spec=combo_spec,
                        stage1_config=stage1_config,
                        stage2_config=Stage2Config(
                            dbscan_eps=float(eps),
                            dbscan_min_samples=int(min_samples),
                            image_pure_area_threshold=image_pure_area_threshold,
                            coord_mode=coord_mode,
                        ),
                    )
                    area_ratio = float(result.stage2.pure_area_ratio)
                    per_image_rows.append(
                        {
                            "image_name": path.name,
                            "image_path": str(path),
                            "dataset": dataset_label,
                            "combo_token": combo_spec.combo_token,
                            "eps": float(eps),
                            "min_samples": int(min_samples),
                            "stage1_threshold": float(combo_spec.stage1_threshold),
                            "selected_patch_count": len(result.stage1.selected_patch_ids),
                            "clustered_patch_count": len(result.stage2.clustered_patch_ids),
                            "clustered_patch_ratio": float(result.stage2.clustered_patch_ratio),
                            "pure_area_ratio": area_ratio,
                            "pred_label_stage2": str(result.stage2.pred_label),
                        }
                    )
                    if dataset_label == "pure":
                        pure_area_ratios.append(area_ratio)
                    else:
                        mix_area_ratios.append(area_ratio)
            row = summarize_candidate(
                combo_token=combo_spec.combo_token,
                eps=float(eps),
                min_samples=int(min_samples),
                pure_area_ratios=pure_area_ratios,
                mix_area_ratios=mix_area_ratios,
                threshold=image_pure_area_threshold,
            )
            row["per_image_rows"] = per_image_rows
            rows.append(row)
    print(
        f"[search] combo {combo_index}/{total_combos} {combo_spec.combo_token} finished in {time.time() - combo_start:.1f}s",
        flush=True,
    )
    return rows


def _write_csv(rows: Sequence[Dict[str, object]], out_path: Path, fieldnames: Sequence[str]) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _ensemble_rows_from_best(best_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_image: Dict[str, Dict[str, object]] = {}
    for combo_row in best_rows:
        combo_token = str(combo_row["combo_token"])
        for row in combo_row.get("per_image_rows", []):
            image_name = str(row["image_name"])
            entry = by_image.setdefault(
                image_name,
                {
                    "image_name": image_name,
                    "image_path": str(row["image_path"]),
                    "dataset": str(row["dataset"]),
                    "combo_predictions": {},
                },
            )
            entry["combo_predictions"][combo_token] = str(row["pred_label_stage2"])

    out: List[Dict[str, object]] = []
    for image_name in sorted(by_image):
        row = by_image[image_name]
        preds = dict(row["combo_predictions"])
        pure_votes = sum(1 for pred in preds.values() if pred == "pure")
        mix_votes = sum(1 for pred in preds.values() if pred == "mix")
        pred_label_final = "pure" if pure_votes > mix_votes else "mix"
        out.append(
            {
                "image_name": image_name,
                "image_path": row["image_path"],
                "dataset": row["dataset"],
                "combo_predictions": preds,
                "pure_votes": pure_votes,
                "mix_votes": mix_votes,
                "pred_label_final": pred_label_final,
                "is_correct": int(pred_label_final == row["dataset"]),
            }
        )
    return out


def _metrics(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total = len(rows)
    pure_total = sum(1 for row in rows if row["dataset"] == "pure")
    mix_total = sum(1 for row in rows if row["dataset"] == "mix")
    pure_correct = sum(1 for row in rows if row["dataset"] == "pure" and row["pred_label_final"] == "pure")
    mix_correct = sum(1 for row in rows if row["dataset"] == "mix" and row["pred_label_final"] == "mix")
    return {
        "total_images": total,
        "accuracy_all": (pure_correct + mix_correct) / total if total else 0.0,
        "accuracy_pure": pure_correct / pure_total if pure_total else 0.0,
        "accuracy_mix": mix_correct / mix_total if mix_total else 0.0,
        "pure_total": pure_total,
        "mix_total": mix_total,
    }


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
    eps_grid = build_eps_grid(args.eps_start, args.eps_stop, args.eps_step)
    min_samples_grid = build_min_samples_grid(args.min_samples_start, args.min_samples_stop)

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    if not pure_paths:
        raise ValueError(f"No .npy files found in pure_dir: {args.pure_dir}")
    if not mix_paths:
        raise ValueError(f"No .npy files found in mix_dir: {args.mix_dir}")

    output_dir = args.output_dir / f"p{int(args.percentile)}" / f"size_{int(args.group_size)}-ratio"
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_manifest = {
        "pure_dir": str(args.pure_dir),
        "mix_dir": str(args.mix_dir),
        "num_pure": int(len(pure_paths)),
        "num_mix": int(len(mix_paths)),
        "pure_paths": [str(path) for path in pure_paths],
        "mix_paths": [str(path) for path in mix_paths],
        "pure_names": [path.name for path in pure_paths],
        "mix_names": [path.name for path in mix_paths],
    }
    (output_dir / "sample_manifest.json").write_text(json.dumps(sample_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    search_config = {
        "percentile": float(args.percentile),
        "group_size": int(args.group_size),
        "eps_start": float(args.eps_start),
        "eps_stop": float(args.eps_stop),
        "eps_step": float(args.eps_step),
        "min_samples_start": int(args.min_samples_start),
        "min_samples_stop": int(args.min_samples_stop),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "coord_mode": args.coord_mode,
        "image_pure_area_threshold": float(args.image_pure_area_threshold),
        "score_metric": "pass_gap",
        "score_tie_break_order": [
            "pure_pass_rate",
            "lower_mix_pass_rate",
            "mean_gap",
            "pure_mean_area_ratio",
            "lower_mix_mean_area_ratio",
            "lower_min_samples",
            "lower_eps",
        ],
        "reported_metrics": [
            "score",
            "pure_pass_rate",
            "mix_pass_rate",
            "mix_reject_rate",
            "pass_gap",
        ],
    }
    (output_dir / "search_config.json").write_text(json.dumps(search_config, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_rows: List[Dict[str, object]] = []
    best_rows: List[Dict[str, object]] = []
    datasets = (("pure", pure_paths), ("mix", mix_paths))
    total_combos = len(combo_specs)
    
    csv_fieldnames = [
        "combo_token", "combo_channels", "min_samples", "eps",
        "pure_mean_area_ratio", "mix_mean_area_ratio", "mean_gap",
        "pure_pass_rate", "mix_pass_rate", "mix_reject_rate", "pass_gap", "score"
    ]
    
    for combo_index, combo_spec in enumerate(combo_specs, start=1):
        rows = _evaluate_combo_eps_grid(
            datasets=datasets,
            combo_spec=combo_spec,
            stage1_config=stage1_config,
            eps_grid=eps_grid,
            min_samples_grid=min_samples_grid,
            coord_mode=args.coord_mode,
            image_pure_area_threshold=args.image_pure_area_threshold,
            combo_index=combo_index,
            total_combos=total_combos,
        )
        best = select_best_eps(rows)
        best_rows.append(best)
        combo_out_dir = output_dir / f"combo-{combo_spec.combo_token}"
        combo_out_dir.mkdir(parents=True, exist_ok=True)
        (combo_out_dir / "eps_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        (combo_out_dir / "best_eps.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")

        combo_summary_rows = []
        for row in rows:
            summary_row = {
                "combo_token": row["combo_token"],
                "combo_channels": list(combo_spec.combo),
                "eps": float(row["eps"]),
                "min_samples": int(row["min_samples"]),
                "pure_mean_area_ratio": float(row["pure_mean_area_ratio"]),
                "mix_mean_area_ratio": float(row["mix_mean_area_ratio"]),
                "mean_gap": float(row["mean_gap"]),
                "pure_pass_rate": float(row["pure_pass_rate"]),
                "mix_pass_rate": float(row["mix_pass_rate"]),
                "mix_reject_rate": float(row["mix_reject_rate"]),
                "pass_gap": float(row["pass_gap"]),
                "score": float(row["score"]),
            }
            combo_summary_rows.append(summary_row)
            summary_rows.append(summary_row)
        
        _write_csv(
            combo_summary_rows,
            combo_out_dir / "eps_rows.csv",
            fieldnames=csv_fieldnames,
        )

    (output_dir / "best_eps_by_combo.json").write_text(json.dumps(best_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(
        summary_rows,
        output_dir / "eps_summary.csv",
        fieldnames=csv_fieldnames,
    )
    training_ensemble_rows = _ensemble_rows_from_best(best_rows)
    training_metrics = _metrics(training_ensemble_rows)
    (output_dir / "training_predictions.json").write_text(
        json.dumps(training_ensemble_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "training_metrics.json").write_text(
        json.dumps(training_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(
        training_ensemble_rows,
        output_dir / "training_predictions.csv",
        fieldnames=["image_name", "image_path", "dataset", "pure_votes", "mix_votes", "pred_label_final", "is_correct"],
    )

    args.records_dir.mkdir(parents=True, exist_ok=True)
    scheme_tag = f"p{int(args.percentile)}_size{int(args.group_size)}"
    records_summary = {
        "scheme": scheme_tag,
        "source_result_dir": str(output_dir),
        "search_config": search_config,
        "sample_manifest": {
            "pure_dir": sample_manifest["pure_dir"],
            "mix_dir": sample_manifest["mix_dir"],
            "num_pure": sample_manifest["num_pure"],
            "num_mix": sample_manifest["num_mix"],
            "pure_names": sample_manifest["pure_names"],
            "mix_names": sample_manifest["mix_names"],
        },
        "best_by_combo": best_rows,
        "best_summary": [
            {
                "combo_token": row["combo_token"],
                "stage1_threshold": row["per_image_rows"][0]["stage1_threshold"] if row.get("per_image_rows") else None,
                "min_samples": row["min_samples"],
                "eps": row["eps"],
                "pure_mean_area_ratio": row["pure_mean_area_ratio"],
                "mix_mean_area_ratio": row["mix_mean_area_ratio"],
                "mean_gap": row["mean_gap"],
                "pure_pass_rate": row["pure_pass_rate"],
                "mix_pass_rate": row["mix_pass_rate"],
                "mix_reject_rate": row["mix_reject_rate"],
                "pass_gap": row["pass_gap"],
                "score": row["score"],
            }
            for row in best_rows
        ],
        "training_metrics": training_metrics,
    }
    (args.records_dir / f"{scheme_tag}_area_stage2_search_summary.json").write_text(
        json.dumps(records_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.records_dir / f"{scheme_tag}_area_sample_manifest.json").write_text(
        json.dumps(sample_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved stage2 area-based eps search outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
