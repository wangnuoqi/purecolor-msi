#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from combo_pipeline_core import ComboSpec, Stage1Config, Stage1Result, Stage2Config, Stage2Result  # noqa: E402
from combo_stage_pipeline import (  # noqa: E402
    load_combo_specs_from_selection_json,
    run_stage1_for_combos,
    run_stage2_for_combo,
    shared_stage1_results_from_stage1_results,
)
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR  # noqa: E402


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_RESULTS_ROOT = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/stage2_eps_results_p2"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/stage2_eps_results_p2_holdout"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate holdout performance for shared-vote stage2 schemes. "
            "Stage1 stays per-combo, then 2-of-3 patch vote feeds each combo's stage2."
        )
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--results_root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--scheme", action="append", default=None, help="Optional relative scheme path, e.g. ratio_shared_vote/p70/size_3")
    return parser


def _parse_size_dir(size_dir: str) -> int:
    match = re.fullmatch(r"size_(\d+)", size_dir)
    if match is None:
        raise ValueError(f"Unsupported size directory: {size_dir}")
    return int(match.group(1))


def _parse_percentile_dir(percentile_dir: str) -> float:
    match = re.fullmatch(r"p(\d+)", percentile_dir)
    if match is None:
        raise ValueError(f"Unsupported percentile directory: {percentile_dir}")
    return float(match.group(1))


def _discover_scheme_dirs(results_root: Path, requested: Sequence[str] | None) -> List[Path]:
    if requested:
        return [results_root / rel for rel in requested]
    out: List[Path] = []
    for best_path in sorted(results_root.glob("*/*/size_*/best_eps_by_combo.json")):
        out.append(best_path.parent)
    return out


def _load_best_param_map(path: Path) -> Dict[str, Dict[str, float]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["combo_token"]): {
            "eps": float(row["eps"]),
            "min_samples": int(row["min_samples"]),
        }
        for row in rows
    }


def _load_reserved_names(path: Path) -> Tuple[set[str], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return set(payload["pure_names"]), set(payload["mix_names"])


def _heldout_paths(root: Path, reserved: set[str]) -> List[Path]:
    return [path for path in sorted(root.glob("*.npy")) if path.name not in reserved]


def _write_csv(rows: Sequence[Dict[str, object]], out_path: Path, fieldnames: Sequence[str]) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _summary(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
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


def _final_vote_from_combo_rows(combo_rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    combo_predictions = {str(row["combo_token"]): str(row["pred_label_stage2"]) for row in combo_rows}
    pure_votes = sum(1 for pred in combo_predictions.values() if pred == "pure")
    mix_votes = sum(1 for pred in combo_predictions.values() if pred == "mix")
    pred_label_final = "pure" if pure_votes > mix_votes else "mix"
    return {
        "combo_predictions": combo_predictions,
        "pure_votes": pure_votes,
        "mix_votes": mix_votes,
        "pred_label_final": pred_label_final,
    }


def _predict_image_shared_vote(
    image_path: Path,
    cube: np.ndarray,
    dataset_label: str,
    combo_specs: Sequence[ComboSpec],
    best_param_map: Dict[str, Dict[str, float]],
    stage1_config: Stage1Config,
    coord_mode: str,
    image_pure_area_threshold: float,
    min_combo_fraction: float,
) -> Dict[str, object]:
    stage1_results = run_stage1_for_combos(
        cube=cube,
        combo_specs=combo_specs,
        stage1_config=stage1_config,
        coord_mode=coord_mode,
    )
    shared_stage1_results = shared_stage1_results_from_stage1_results(
        stage1_results=stage1_results,
        min_combo_fraction=min_combo_fraction,
    )
    shared_patch_ids = list(shared_stage1_results[0].selected_patch_ids) if shared_stage1_results else []

    combo_rows: List[Dict[str, object]] = []
    for combo_spec, base_stage1_result, shared_stage1_result in zip(combo_specs, stage1_results, shared_stage1_results):
        params = best_param_map[combo_spec.combo_token]
        stage2_result = run_stage2_for_combo(
            image_shape=cube.shape[:2],
            stage1_result=shared_stage1_result,
            stage2_config=Stage2Config(
                dbscan_eps=float(params["eps"]),
                dbscan_min_samples=int(params["min_samples"]),
                image_pure_area_threshold=image_pure_area_threshold,
                coord_mode=coord_mode,
            ),
        )
        combo_rows.append(
            {
                "combo_token": combo_spec.combo_token,
                "combo_channels": list(combo_spec.combo),
                "stage1_threshold": float(combo_spec.stage1_threshold),
                "eps": float(params["eps"]),
                "min_samples": int(params["min_samples"]),
                "combo_stage1_selected_patch_ids_before_vote": list(base_stage1_result.selected_patch_ids),
                "combo_stage1_selected_patch_count_before_vote": len(base_stage1_result.selected_patch_ids),
                "shared_stage1_selected_patch_ids": shared_patch_ids,
                "shared_stage1_selected_patch_count": len(shared_patch_ids),
                "shared_stage1_vote_ratio": float(min_combo_fraction),
                "clustered_patch_ids": list(stage2_result.clustered_patch_ids),
                "clustered_patch_count": len(stage2_result.clustered_patch_ids),
                "clustered_patch_ratio": float(stage2_result.clustered_patch_ratio),
                "pure_area_ratio": float(stage2_result.pure_area_ratio),
                "pred_label_stage2": str(stage2_result.pred_label),
            }
        )

    final_vote = _final_vote_from_combo_rows(combo_rows)
    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "dataset": dataset_label,
        "combo_rows": combo_rows,
        "combo_predictions": final_vote["combo_predictions"],
        "pure_votes": final_vote["pure_votes"],
        "mix_votes": final_vote["mix_votes"],
        "pred_label_final": final_vote["pred_label_final"],
        "is_correct": int(final_vote["pred_label_final"] == dataset_label),
    }


def _evaluate_scheme(
    scheme_dir: Path,
    results_root: Path,
    selection_json: Path,
    pure_dir: Path,
    mix_dir: Path,
    output_root: Path,
    stage1_config: Stage1Config,
) -> Dict[str, object]:
    if not scheme_dir.exists():
        raise FileNotFoundError(f"Scheme directory not found: {scheme_dir}")

    best_eps_json = scheme_dir / "best_eps_by_combo.json"
    sample_manifest = scheme_dir / "sample_manifest.json"
    search_config_json = scheme_dir / "search_config.json"
    if not best_eps_json.exists() or not sample_manifest.exists() or not search_config_json.exists():
        raise FileNotFoundError(f"Missing required result files under {scheme_dir}")

    search_config = json.loads(search_config_json.read_text(encoding="utf-8"))
    best_param_map = _load_best_param_map(best_eps_json)
    reserved_pure, reserved_mix = _load_reserved_names(sample_manifest)
    pure_paths = _heldout_paths(pure_dir, reserved_pure)
    mix_paths = _heldout_paths(mix_dir, reserved_mix)

    percentile = _parse_percentile_dir(scheme_dir.parent.name)
    group_size = _parse_size_dir(scheme_dir.name)
    combo_specs = load_combo_specs_from_selection_json(
        selection_json=selection_json,
        percentile=percentile,
        group_size=group_size,
    )

    coord_mode = str(search_config.get("coord_mode", "sum_ratio"))
    image_pure_area_threshold = float(search_config.get("image_pure_area_threshold", 0.60))
    min_combo_fraction = float(search_config.get("min_combo_fraction", 2.0 / 3.0))

    rows: List[Dict[str, object]] = []
    scheme_label = str(scheme_dir.relative_to(results_root))
    total_holdout = len(pure_paths) + len(mix_paths)
    processed = 0
    print(
        f"[scheme] {scheme_label} | holdout_pure={len(pure_paths)} holdout_mix={len(mix_paths)} total={total_holdout}",
        flush=True,
    )
    for dataset_label, paths in (("pure", pure_paths), ("mix", mix_paths)):
        dataset_total = len(paths)
        for dataset_idx, path in enumerate(paths, start=1):
            processed += 1
            print(
                f"[holdout] {scheme_label} | {dataset_label} {dataset_idx}/{dataset_total} | overall {processed}/{total_holdout} | {path.name}",
                flush=True,
            )
            cube = np.load(path)
            rows.append(
                _predict_image_shared_vote(
                    image_path=path,
                    cube=cube,
                    dataset_label=dataset_label,
                    combo_specs=combo_specs,
                    best_param_map=best_param_map,
                    stage1_config=stage1_config,
                    coord_mode=coord_mode,
                    image_pure_area_threshold=image_pure_area_threshold,
                    min_combo_fraction=min_combo_fraction,
                )
            )

    metrics = _summary(rows)
    out_dir = output_root / scheme_dir.relative_to(results_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "holdout_predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "holdout_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(
        rows,
        out_dir / "holdout_predictions.csv",
        fieldnames=[
            "image_name",
            "image_path",
            "dataset",
            "pred_label_final",
            "is_correct",
            "pure_votes",
            "mix_votes",
        ],
    )
    result_summary = {
        "scheme_dir": str(scheme_dir),
        "output_dir": str(out_dir),
        "percentile": percentile,
        "group_size": group_size,
        "coord_mode": coord_mode,
        "image_pure_area_threshold": image_pure_area_threshold,
        "min_combo_fraction": min_combo_fraction,
        "holdout_metrics": metrics,
        "holdout_pure_count": len(pure_paths),
        "holdout_mix_count": len(mix_paths),
    }
    (out_dir / "scheme_summary.json").write_text(json.dumps(result_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[done] {scheme_label} | accuracy_all={metrics['accuracy_all']:.4f} accuracy_pure={metrics['accuracy_pure']:.4f} accuracy_mix={metrics['accuracy_mix']:.4f}",
        flush=True,
    )
    return result_summary


def main() -> None:
    args = build_arg_parser().parse_args()
    stage1_config = Stage1Config(
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    scheme_dirs = _discover_scheme_dirs(args.results_root, args.scheme)
    if not scheme_dirs:
        raise ValueError(f"No scheme directories found under {args.results_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"[start] evaluating {len(scheme_dirs)} scheme(s) from {args.results_root}", flush=True)
    summaries = [
        _evaluate_scheme(
            scheme_dir=scheme_dir,
            results_root=args.results_root,
            selection_json=args.selection_json,
            pure_dir=args.pure_dir,
            mix_dir=args.mix_dir,
            output_root=args.output_root,
            stage1_config=stage1_config,
        )
        for scheme_dir in scheme_dirs
    ]
    (args.output_root / "summary_all_schemes.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
