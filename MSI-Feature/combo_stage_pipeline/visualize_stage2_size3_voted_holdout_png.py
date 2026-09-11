#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict, List


THIS_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = THIS_DIR / "visualize_stage2_size3_voted_holdout.py"


def _load_base_module():
    spec = importlib.util.spec_from_file_location("visualize_stage2_size3_voted_holdout_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


base = _load_base_module()


def _run_holdout_png(args) -> None:
    combo_specs = base.load_combo_specs_from_selection_json(
        selection_json=args.selection_json,
        percentile=args.percentile,
        group_size=args.group_size,
    )
    best_param_map = base._load_best_param_map(args.best_eps_json, args.min_samples)
    reserved_pure, reserved_mix = base._load_reserved_names(args.sample_manifest)
    pure_paths = base._heldout_paths(args.pure_dir, reserved_pure)
    mix_paths = base._heldout_paths(args.mix_dir, reserved_mix)
    stage1_config = base.Stage1Config(
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )

    vis_root = args.output_dir / "visuals"
    vis_pure_dir = vis_root / "pure"
    vis_mix_dir = vis_root / "mix"
    wrong_dir = args.output_dir / "wrong_cases"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_pure_dir.mkdir(parents=True, exist_ok=True)
    vis_mix_dir.mkdir(parents=True, exist_ok=True)
    wrong_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    pure_vis_count = 0
    total_images = len(pure_paths) + len(mix_paths)
    processed_images = 0
    holdout_start = base.time.time()
    for dataset_label, paths, vis_dir in (
        ("pure", pure_paths, vis_pure_dir),
        ("mix", mix_paths, vis_mix_dir),
    ):
        dataset_total = len(paths)
        for dataset_idx, path in enumerate(paths, start=1):
            cube = base.np.load(path)
            disp_img = base._display_image_for_cube(path, cube, args.jpg_dir)
            save_visual = dataset_label == "mix" or pure_vis_count < args.keep_pure_vis
            visual_path = vis_dir / f"{path.stem}.png" if save_visual else None
            prediction = base._predict_image_voted(
                image_path=path,
                cube=cube,
                dataset_label=dataset_label,
                combo_specs=combo_specs,
                best_param_map=best_param_map,
                stage1_config=stage1_config,
                coord_mode=args.coord_mode,
                image_pure_area_threshold=args.image_pure_area_threshold,
                min_combo_fraction=args.min_combo_fraction,
            )
            base._render_2x4(
                image_path=path,
                cube=cube,
                disp_img=disp_img,
                prediction=prediction,
                out_path=visual_path,
            )
            row = {
                "image_name": path.name,
                "image_path": str(path),
                "dataset": dataset_label,
                "pred_label_final": prediction["pred_label_final"],
                "is_correct": prediction["is_correct"],
                "pure_votes": prediction["pure_votes"],
                "mix_votes": prediction["mix_votes"],
                "voted_stage2_patch_count": prediction["voted_stage2_patch_count"],
                "voted_stage2_patch_ids": prediction["voted_stage2_patch_ids"],
                "combo_predictions": prediction["combo_predictions"],
                "combo_rows": [
                    {key: value for key, value in combo_row.items() if not key.startswith("_")}
                    for combo_row in prediction["combo_rows"]
                ],
                "visual_path": str(visual_path) if visual_path is not None else "",
            }
            rows.append(row)
            if dataset_label == "pure":
                pure_vis_count += 1
            if not prediction["is_correct"] and visual_path is not None and visual_path.exists():
                wrong_path = wrong_dir / f"{dataset_label}__gt-{dataset_label}__pred-{prediction['pred_label_final']}__{path.stem}.png"
                wrong_path.write_bytes(visual_path.read_bytes())
            processed_images += 1
            base._print_progress(
                processed=processed_images,
                total=total_images,
                dataset_label=dataset_label,
                dataset_idx=dataset_idx,
                dataset_total=dataset_total,
                start_time=holdout_start,
            )

    metrics = base._summary(rows)
    if total_images > 0:
        print("", flush=True)
    (args.output_dir / "holdout_predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "holdout_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    base._write_csv(
        rows,
        args.output_dir / "holdout_predictions.csv",
        fieldnames=[
            "image_name",
            "image_path",
            "dataset",
            "pred_label_final",
            "is_correct",
            "pure_votes",
            "mix_votes",
            "voted_stage2_patch_count",
            "visual_path",
        ],
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = base.build_arg_parser()
    parser.description = "PNG version of non-shared-vote holdout visualization."
    args = parser.parse_args()
    _run_holdout_png(args)


if __name__ == "__main__":
    main()
