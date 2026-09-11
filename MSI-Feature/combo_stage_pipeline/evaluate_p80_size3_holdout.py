#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from combo_pipeline_core import Stage1Config, Stage2Config, pixel_coverage_mask
from combo_stage_pipeline import load_combo_specs_from_selection_json, run_combo_pipeline
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_BEST_EPS_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/search_records/p80_size3_stage2_search_summary.json"
)
DEFAULT_SAMPLE_MANIFEST = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/search_records/p80_size3_sample_manifest.json"
)
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/p80_size3_holdout_eval")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate p80 size3 thresholds on held-out data, excluding the recorded training samples, and save visualizations."
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--best_eps_json", type=Path, default=DEFAULT_BEST_EPS_JSON)
    parser.add_argument("--sample_manifest", type=Path, default=DEFAULT_SAMPLE_MANIFEST)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--percentile", type=float, default=80.0)
    parser.add_argument("--group_size", type=int, default=3)
    parser.add_argument("--keep_pure_vis", type=int, default=50)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--coord_mode", choices=("sum_ratio", "l2_sum_ratio", "l2_mean"), default="sum_ratio")
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--min_samples", type=int, default=2)
    return parser


def _jpg_key_from_array_name(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("pure-") or stem.startswith("mix-"):
        stem = stem.split("-", 1)[1]
    return stem.split("_1024x768", 1)[0]


def _load_display_image(array_path: Path, jpg_dir: Path, target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    jpg_path = jpg_dir / f"{_jpg_key_from_array_name(array_path.name)}.jpg"
    if not jpg_path.exists():
        return None
    target_h, target_w = target_hw
    with Image.open(jpg_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def _normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    buf = img.astype(np.float32, copy=False)
    min_value = float(buf.min()) if buf.size else 0.0
    max_value = float(buf.max()) if buf.size else 0.0
    value_range = max_value - min_value
    if value_range > 0.0:
        normalized = (buf - min_value) / value_range
    else:
        normalized = np.zeros_like(buf, dtype=np.float32)
    normalized = np.clip(normalized, 0.0, 1.0)
    return np.power(normalized, 1.0 / gamma if gamma > 0 else 1.0)


def _display_image_for_cube(array_path: Path, cube: np.ndarray, jpg_dir: Path) -> np.ndarray:
    disp_img = _load_display_image(array_path=array_path, jpg_dir=jpg_dir, target_hw=cube.shape[:2])
    if disp_img is not None:
        return disp_img
    return _normalize_for_display(cube[..., :3])


def _rgba_overlay(mask: np.ndarray, color: Tuple[float, float, float], alpha: float = 0.32) -> np.ndarray:
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = 0.0
    overlay[mask, 3] = alpha
    return overlay


def _load_best_eps_map(path: Path) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "best_by_combo" in payload:
        rows = payload["best_by_combo"]
    else:
        rows = payload
    return {str(row["combo_token"]): float(row["eps"]) for row in rows}


def _load_reserved_names(path: Path) -> Tuple[set[str], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return set(payload["pure_names"]), set(payload["mix_names"])


def _heldout_paths(root: Path, reserved: set[str]) -> List[Path]:
    return [path for path in sorted(root.glob("*.npy")) if path.name not in reserved]


def _render_2x3(
    image_path: Path,
    cube: np.ndarray,
    disp_img: np.ndarray,
    combo_specs,
    best_eps_map: Dict[str, float],
    stage1_config: Stage1Config,
    image_pure_area_threshold: float,
    min_samples: int,
    coord_mode: str,
    out_path: Optional[Path],
) -> Dict[str, str]:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=200)
    overlay_color = (1.0, 0.0, 0.0)
    combo_predictions: Dict[str, str] = {}
    for col, combo_spec in enumerate(combo_specs):
        eps = best_eps_map[combo_spec.combo_token]
        result = run_combo_pipeline(
            cube=cube,
            combo_spec=combo_spec,
            stage1_config=stage1_config,
            stage2_config=Stage2Config(
                dbscan_eps=float(eps),
                dbscan_min_samples=min_samples,
                image_pure_area_threshold=image_pure_area_threshold,
                coord_mode=coord_mode,
            ),
        )
        combo_predictions[combo_spec.combo_token] = result.stage2.pred_label
        patch_bboxes = result.stage1.patch_bboxes
        mask = pixel_coverage_mask(cube.shape[:2], patch_bboxes, result.stage2.clustered_patch_ids)

        ax = axes[0, col]
        ax.imshow(disp_img)
        ax.imshow(_rgba_overlay(mask, overlay_color, alpha=0.34))
        ax.set_title(
            f"combo {combo_spec.combo_token}\n"
            f"th1={combo_spec.stage1_threshold:.4f}, eps={eps:.4f}\n"
            f"cluster_ratio={result.stage2.clustered_patch_ratio:.3f}, pred={result.stage2.pred_label}"
        )
        ax.set_axis_off()

        all_points = np.asarray([feat.coord for feat in result.stage1.patch_features], dtype=np.float64)
        stage1_idx = np.asarray(result.stage2.threshold_patch_ids, dtype=int)
        stage2_idx = np.asarray(result.stage2.clustered_patch_ids, dtype=int)
        ax = axes[1, col]
        if all_points.size > 0:
            ax.scatter(all_points[:, 0], all_points[:, 1], s=10, c="#d9d9d9", alpha=0.60, linewidths=0.0)
        if stage1_idx.size > 0:
            stage1_pts = all_points[stage1_idx]
            ax.scatter(stage1_pts[:, 0], stage1_pts[:, 1], s=16, c="#457b9d", alpha=0.85, linewidths=0.0)
        if stage2_idx.size > 0:
            stage2_pts = all_points[stage2_idx]
            ax.scatter(stage2_pts[:, 0], stage2_pts[:, 1], s=22, c="#c1121f", alpha=0.95, linewidths=0.0)
        ax.set_title(
            f"scatter {combo_spec.combo_token}\n"
            f"all={len(result.stage1.patch_features)}, "
            f"s1={len(result.stage2.threshold_patch_ids)}, "
            f"s2={len(result.stage2.clustered_patch_ids)}"
        )
        ax.set_xlabel("coord x")
        ax.set_ylabel("coord y")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)

    fig.suptitle(f"P80 size3 holdout | {image_path.name}", fontsize=14, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return combo_predictions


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


def main() -> None:
    args = build_arg_parser().parse_args()
    combo_specs = load_combo_specs_from_selection_json(
        selection_json=args.selection_json,
        percentile=args.percentile,
        group_size=args.group_size,
    )
    best_eps_map = _load_best_eps_map(args.best_eps_json)
    reserved_pure, reserved_mix = _load_reserved_names(args.sample_manifest)
    pure_paths = _heldout_paths(args.pure_dir, reserved_pure)
    mix_paths = _heldout_paths(args.mix_dir, reserved_mix)

    stage1_config = Stage1Config(
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    output_dir = args.output_dir
    vis_pure_dir = output_dir / "visuals" / "pure"
    vis_mix_dir = output_dir / "visuals" / "mix"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_pure_dir.mkdir(parents=True, exist_ok=True)
    vis_mix_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    pure_vis_count = 0
    for dataset_label, paths, vis_dir in (
        ("pure", pure_paths, vis_pure_dir),
        ("mix", mix_paths, vis_mix_dir),
    ):
        for path in paths:
            cube = np.load(path)
            disp_img = _display_image_for_cube(path, cube, args.jpg_dir)
            save_visual = dataset_label == "mix" or pure_vis_count < args.keep_pure_vis
            visual_path = vis_dir / f"{path.stem}.png" if save_visual else None
            combo_predictions = _render_2x3(
                image_path=path,
                cube=cube,
                disp_img=disp_img,
                combo_specs=combo_specs,
                best_eps_map=best_eps_map,
                stage1_config=stage1_config,
                image_pure_area_threshold=args.image_pure_area_threshold,
                min_samples=args.min_samples,
                coord_mode=args.coord_mode,
                out_path=visual_path,
            )
            pure_votes = sum(1 for pred in combo_predictions.values() if pred == "pure")
            mix_votes = sum(1 for pred in combo_predictions.values() if pred == "mix")
            pred_label = "pure" if pure_votes > mix_votes else "mix"
            rows.append(
                {
                    "image_name": path.name,
                    "image_path": str(path),
                    "dataset": dataset_label,
                    "pred_label_final": pred_label,
                    "is_correct": int(pred_label == dataset_label),
                    "pure_votes": pure_votes,
                    "mix_votes": mix_votes,
                    "combo_predictions": combo_predictions,
                    "visual_path": str(visual_path) if visual_path is not None else "",
                }
            )
            if dataset_label == "pure":
                pure_vis_count += 1

    metrics = _summary(rows)
    (output_dir / "holdout_predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "holdout_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(
        rows,
        output_dir / "holdout_predictions.csv",
        fieldnames=[
            "image_name",
            "image_path",
            "dataset",
            "pred_label_final",
            "is_correct",
            "pure_votes",
            "mix_votes",
            "visual_path",
        ],
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
