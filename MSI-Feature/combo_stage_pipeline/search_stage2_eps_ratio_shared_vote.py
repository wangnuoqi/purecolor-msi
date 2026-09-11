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
from combo_stage_pipeline import (  # noqa: E402
    load_combo_specs_from_selection_json,
    run_stage1_for_combos,
    run_stage2_for_combo,
    shared_stage1_results_from_stage1_results,
)
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, sample_paths  # noqa: E402


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/stage2_eps_results_p2"
)
DEFAULT_RECORDS_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/search_records"
)
SEARCH_MODE_DIRNAME = "ratio_shared_vote"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Search DBSCAN eps and min_samples for stage2 using a shared stage1 pure-patch vote. "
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
    parser.add_argument("--min_combo_fraction", type=float, default=2.0 / 3.0)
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
            float(row["pass_gap"]),
            float(row["pure_pass_rate"]),
            -float(row["mix_pass_rate"]),
            float(row["mean_gap"]),
            float(row["pure_mean_area_ratio"]),
            -float(row["mix_mean_area_ratio"]),
            -float(row["min_samples"]),
            -float(row["eps"]),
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


def _build_stage1_vote_cache(
    datasets: Sequence[tuple[str, Sequence[Path]]],
    combo_specs,
    stage1_config: Stage1Config,
    coord_mode: str,
    min_combo_fraction: float,
) -> List[Dict[str, object]]:
    cache_rows: List[Dict[str, object]] = []
    for dataset_label, paths in datasets:
        for path in paths:
            cube = np.load(path)
            base_stage1_results = run_stage1_for_combos(
                cube=cube,
                combo_specs=combo_specs,
                stage1_config=stage1_config,
                coord_mode=coord_mode,
            )
            shared_stage1_results = shared_stage1_results_from_stage1_results(
                stage1_results=base_stage1_results,
                min_combo_fraction=min_combo_fraction,
            )
            cache_rows.append(
                {
                    "dataset": dataset_label,
                    "image_name": path.name,
                    "image_path": str(path),
                    "image_shape": tuple(int(v) for v in cube.shape[:2]),
                    "base_stage1_results": base_stage1_results,
                    "shared_stage1_results": shared_stage1_results,
                }
            )
    return cache_rows


def _evaluate_shared_vote_grid(
    stage1_vote_cache: Sequence[Dict[str, object]],
    combo_specs,
    eps_grid: np.ndarray,
    min_samples_grid: Sequence[int],
    coord_mode: str,
    image_pure_area_threshold: float,
    min_combo_fraction: float,
) -> Dict[str, List[Dict[str, object]]]:
    rows_by_combo: Dict[str, List[Dict[str, object]]] = {spec.combo_token: [] for spec in combo_specs}
    total_candidates = len(min_samples_grid) * len(eps_grid)
    candidate_idx = 0
    search_start = time.time()

    for min_samples in min_samples_grid:
        for eps in eps_grid:
            candidate_idx += 1
            print(
                f"[search] candidate {candidate_idx}/{total_candidates} | min_samples={min_samples} eps={eps:.4f}",
                flush=True,
            )
            pure_area_ratios_by_combo: Dict[str, List[float]] = {spec.combo_token: [] for spec in combo_specs}
            mix_area_ratios_by_combo: Dict[str, List[float]] = {spec.combo_token: [] for spec in combo_specs}
            per_image_rows_by_combo: Dict[str, List[Dict[str, object]]] = {spec.combo_token: [] for spec in combo_specs}

            stage2_config = Stage2Config(
                dbscan_eps=float(eps),
                dbscan_min_samples=int(min_samples),
                image_pure_area_threshold=image_pure_area_threshold,
                coord_mode=coord_mode,
            )
            for cache_row in stage1_vote_cache:
                dataset_label = str(cache_row["dataset"])
                image_shape = cache_row["image_shape"]
                image_name = str(cache_row["image_name"])
                image_path = str(cache_row["image_path"])
                base_stage1_results = cache_row["base_stage1_results"]
                shared_stage1_results = cache_row["shared_stage1_results"]
                shared_patch_ids = list(shared_stage1_results[0].selected_patch_ids) if shared_stage1_results else []

                for combo_spec, base_stage1_result, shared_stage1_result in zip(
                    combo_specs,
                    base_stage1_results,
                    shared_stage1_results,
                ):
                    stage2_result = run_stage2_for_combo(
                        image_shape=image_shape,
                        stage1_result=shared_stage1_result,
                        stage2_config=stage2_config,
                    )
                    area_ratio = float(stage2_result.pure_area_ratio)
                    row = {
                        "image_name": image_name,
                        "image_path": image_path,
                        "dataset": dataset_label,
                        "combo_token": combo_spec.combo_token,
                        "eps": float(eps),
                        "min_samples": int(min_samples),
                        "stage1_threshold": float(combo_spec.stage1_threshold),
                        "combo_stage1_selected_patch_count_before_vote": len(base_stage1_result.selected_patch_ids),
                        "shared_stage1_selected_patch_ids": shared_patch_ids,
                        "shared_stage1_selected_patch_count": len(shared_patch_ids),
                        "shared_stage1_vote_ratio": float(min_combo_fraction),
                        "clustered_patch_count": len(stage2_result.clustered_patch_ids),
                        "clustered_patch_ratio": float(stage2_result.clustered_patch_ratio),
                        "pure_area_ratio": area_ratio,
                        "pred_label_stage2": str(stage2_result.pred_label),
                    }
                    per_image_rows_by_combo[combo_spec.combo_token].append(row)
                    if dataset_label == "pure":
                        pure_area_ratios_by_combo[combo_spec.combo_token].append(area_ratio)
                    else:
                        mix_area_ratios_by_combo[combo_spec.combo_token].append(area_ratio)

            for combo_spec in combo_specs:
                combo_token = combo_spec.combo_token
                row = summarize_candidate(
                    combo_token=combo_token,
                    eps=float(eps),
                    min_samples=int(min_samples),
                    pure_area_ratios=pure_area_ratios_by_combo[combo_token],
                    mix_area_ratios=mix_area_ratios_by_combo[combo_token],
                    threshold=image_pure_area_threshold,
                )
                row["per_image_rows"] = per_image_rows_by_combo[combo_token]
                rows_by_combo[combo_token].append(row)

    print(f"[search] shared-vote search finished in {time.time() - search_start:.1f}s", flush=True)
    return rows_by_combo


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

    output_dir = args.output_dir / SEARCH_MODE_DIRNAME / f"p{int(args.percentile)}" / f"size_{int(args.group_size)}"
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
        "min_combo_fraction": float(args.min_combo_fraction),
        "score_metric": "pure_area_ratio_pass_gap",
        "stage1_mode": "shared_vote",
    }
    (output_dir / "search_config.json").write_text(json.dumps(search_config, ensure_ascii=False, indent=2), encoding="utf-8")

    datasets = (("pure", pure_paths), ("mix", mix_paths))
    stage1_vote_cache = _build_stage1_vote_cache(
        datasets=datasets,
        combo_specs=combo_specs,
        stage1_config=stage1_config,
        coord_mode=args.coord_mode,
        min_combo_fraction=args.min_combo_fraction,
    )
    rows_by_combo = _evaluate_shared_vote_grid(
        stage1_vote_cache=stage1_vote_cache,
        combo_specs=combo_specs,
        eps_grid=eps_grid,
        min_samples_grid=min_samples_grid,
        coord_mode=args.coord_mode,
        image_pure_area_threshold=args.image_pure_area_threshold,
        min_combo_fraction=args.min_combo_fraction,
    )

    summary_rows: List[Dict[str, object]] = []
    best_rows: List[Dict[str, object]] = []
    for combo_spec in combo_specs:
        combo_token = combo_spec.combo_token
        rows = rows_by_combo[combo_token]
        best = select_best_eps(rows)
        best_rows.append(best)
        combo_out_dir = output_dir / f"combo-{combo_token}"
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
            fieldnames=[
                "combo_token",
                "combo_channels",
                "min_samples",
                "eps",
                "pure_mean_area_ratio",
                "mix_mean_area_ratio",
                "mean_gap",
                "pure_pass_rate",
                "mix_pass_rate",
                "mix_reject_rate",
                "pass_gap",
                "score",
            ],
        )

    (output_dir / "best_eps_by_combo.json").write_text(json.dumps(best_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(
        summary_rows,
        output_dir / "eps_summary.csv",
        fieldnames=[
            "combo_token",
            "combo_channels",
            "min_samples",
            "eps",
            "pure_mean_area_ratio",
            "mix_mean_area_ratio",
            "mean_gap",
            "pure_pass_rate",
            "mix_pass_rate",
            "mix_reject_rate",
            "pass_gap",
            "score",
        ],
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
    vote_tag = int(round(float(args.min_combo_fraction) * 100))
    scheme_tag = f"p{int(args.percentile)}_size{int(args.group_size)}_sharedvote{vote_tag}"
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
                "shared_stage1_vote_ratio": row["per_image_rows"][0]["shared_stage1_vote_ratio"] if row.get("per_image_rows") else None,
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
    (args.records_dir / f"{scheme_tag}_ratio_stage2_search_summary.json").write_text(
        json.dumps(records_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.records_dir / f"{scheme_tag}_ratio_sample_manifest.json").write_text(
        json.dumps(sample_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved shared-vote stage2 ratio-based search outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
