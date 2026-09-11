#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
MPLCONFIGDIR = THIS_DIR / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image


ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from combo_pipeline_core import Stage1Config, Stage2Config, pixel_coverage_mask, resolve_requested_paths  # noqa: E402
from combo_stage_pipeline import load_combo_specs_from_selection_json, run_combo_pipeline  # noqa: E402
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, sample_paths  # noqa: E402


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_BEST_EPS_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/stage2_eps_ratio_search_results/p80/size_3-ratio/best_eps_by_combo.json"
)
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/vis_stage2_threshold_triplet"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize stage2-selected regions and scatter clustering for the 3 combos of one structure."
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--best_eps_json", type=Path, default=DEFAULT_BEST_EPS_JSON)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--percentile", type=float, default=80.0)
    parser.add_argument("--group_size", type=int, default=3)
    parser.add_argument("--dataset", choices=("pure", "mix"), default="pure")
    parser.add_argument("--image_name", type=str, default=None)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--coord_mode", choices=("sum_ratio", "l2_sum_ratio", "l2_mean"), default="sum_ratio")
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--min_samples", type=int, default=None)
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


def _pick_image_path(dataset: str, pure_dir: Path, mix_dir: Path, image_name: Optional[str]) -> Path:
    root = pure_dir if dataset == "pure" else mix_dir
    if image_name:
        matches = resolve_requested_paths(root, [image_name])
        if not matches:
            raise ValueError(f"Could not resolve image {image_name} under {root}")
        return matches[0]
    paths = sample_paths(root, 1)
    if not paths:
        raise ValueError(f"No .npy files found under {root}")
    return paths[0]


def _rgba_overlay(mask: np.ndarray, color=(0.89, 0.10, 0.11), alpha: float = 0.34) -> np.ndarray:
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = 0.0
    overlay[mask, 3] = alpha
    return overlay


def _load_best_param_map(path: Path, fallback_min_samples: Optional[int]) -> Dict[str, Dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["best_by_combo"] if isinstance(payload, dict) and "best_by_combo" in payload else payload
    out: Dict[str, Dict[str, float]] = {}
    for row in rows:
        token = str(row["combo_token"])
        out[token] = {
            "eps": float(row["eps"]),
            "min_samples": int(row.get("min_samples", fallback_min_samples if fallback_min_samples is not None else 2)),
        }
    return out


def _run_combo_results(
    cube: np.ndarray,
    combo_specs,
    best_param_map: Dict[str, Dict[str, float]],
    stage1_config: Stage1Config,
    coord_mode: str,
    image_pure_area_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for combo_spec in combo_specs:
        params = best_param_map[combo_spec.combo_token]
        result = run_combo_pipeline(
            cube=cube,
            combo_spec=combo_spec,
            stage1_config=stage1_config,
            stage2_config=Stage2Config(
                dbscan_eps=float(params["eps"]),
                dbscan_min_samples=int(params["min_samples"]),
                image_pure_area_threshold=image_pure_area_threshold,
                coord_mode=coord_mode,
            ),
        )
        rows.append(
            {
                "combo_spec": combo_spec,
                "eps": float(params["eps"]),
                "min_samples": int(params["min_samples"]),
                "stage1_result": result.stage1,
                "stage2_result": result.stage2,
            }
        )
    return rows


def _draw_patch_grid(ax, patch_bboxes: Sequence[Tuple[int, int, int, int]]) -> None:
    for bbox in patch_bboxes:
        x0, y0, x1, y1 = bbox
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#d1d5db",
                linewidth=0.45,
                alpha=0.70,
            )
        )


def _scatter_axis_labels(combo: Sequence[int]) -> tuple[str, str]:
    c1, c2, c3 = [int(v) for v in combo]
    x_label = f"c{c1}/(c{c1}+c{c2}+c{c3})"
    y_label = f"c{c3}/(c{c1}+c{c2}+c{c3})"
    return x_label, y_label


def render_stage2_triplet_figure(
    image_path: Path,
    cube: np.ndarray,
    disp_img: np.ndarray,
    combo_specs,
    combo_results: Sequence[Dict[str, object]],
    out_path: Path,
) -> Path:
    if len(combo_specs) != 3 or len(combo_results) != 3:
        raise ValueError("render_stage2_triplet_figure expects exactly 3 combos")

    fig = plt.figure(figsize=(22, 9.2), dpi=180)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0, 1.0, 1.0])

    ax00 = fig.add_subplot(gs[:, 0])
    ax00.imshow(disp_img)
    _draw_patch_grid(ax00, combo_results[0]["stage1_result"].patch_bboxes)
    ax00.set_title("Origin image", fontsize=14, pad=5)
    ax00.set_axis_off()

    all_scatter_points = [
        np.asarray([feat.coord for feat in combo_row["stage1_result"].patch_features], dtype=np.float64)
        for combo_row in combo_results
    ]
    nonempty_points = [pts for pts in all_scatter_points if pts.size > 0]
    if nonempty_points:
        stacked = np.concatenate(nonempty_points, axis=0)
        x_min = float(np.min(stacked[:, 0]))
        x_max = float(np.max(stacked[:, 0]))
        y_min = float(np.min(stacked[:, 1]))
        y_max = float(np.max(stacked[:, 1]))
        x_pad = max((x_max - x_min) * 0.08, 1e-3)
        y_pad = max((y_max - y_min) * 0.08, 1e-3)
    else:
        x_min, x_max, y_min, y_max = 0.0, 1.0, 0.0, 1.0
        x_pad = y_pad = 0.05

    for idx, combo_row in enumerate(combo_results, start=1):
        combo_spec = combo_row["combo_spec"]
        stage1_result = combo_row["stage1_result"]
        stage2_result = combo_row["stage2_result"]

        mask = pixel_coverage_mask(
            cube.shape[:2],
            stage1_result.patch_bboxes,
            stage2_result.clustered_patch_ids,
        )
        ax_top = fig.add_subplot(gs[0, idx])
        ax_top.imshow(disp_img)
        ax_top.imshow(_rgba_overlay(mask))
        _draw_patch_grid(ax_top, stage1_result.patch_bboxes)
        ax_top.set_title(f"Stage1 | combo {combo_spec.combo_token}", fontsize=14, pad=5)
        ax_top.set_axis_off()

        ax_bottom = fig.add_subplot(gs[1, idx])
        all_points = np.asarray([feat.coord for feat in stage1_result.patch_features], dtype=np.float64)
        stage1_idx = np.asarray(stage2_result.threshold_patch_ids, dtype=int)
        stage2_idx = np.asarray(stage2_result.clustered_patch_ids, dtype=int)
        if stage1_idx.size > 0:
            stage1_pts = all_points[stage1_idx]
            ax_bottom.scatter(stage1_pts[:, 0], stage1_pts[:, 1], s=18, c="#2563eb", alpha=0.85, linewidths=0.0)
        if stage2_idx.size > 0:
            stage2_pts = all_points[stage2_idx]
            ax_bottom.scatter(stage2_pts[:, 0], stage2_pts[:, 1], s=24, c="#dc2626", alpha=0.95, linewidths=0.0)
        ax_bottom.set_title(f"Stage2 | combo {combo_spec.combo_token}", fontsize=14, pad=5)
        ax_bottom.set_xlim(x_min - x_pad, x_max + x_pad)
        ax_bottom.set_ylim(y_min - y_pad, y_max + y_pad)
        ax_bottom.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
        xlabel, ylabel = _scatter_axis_labels(combo_spec.combo)
        ax_bottom.set_xlabel(xlabel, fontsize=10, labelpad=2)
        ax_bottom.set_ylabel(ylabel, fontsize=10, labelpad=2)
        ax_bottom.tick_params(axis="both", labelsize=9)

    fig.subplots_adjust(left=0.04, right=0.995, top=0.965, bottom=0.10, wspace=0.26, hspace=0.18)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


def main() -> None:
    args = build_arg_parser().parse_args()
    combo_specs = load_combo_specs_from_selection_json(
        selection_json=args.selection_json,
        percentile=args.percentile,
        group_size=args.group_size,
    )
    best_param_map = _load_best_param_map(args.best_eps_json, args.min_samples)
    image_path = _pick_image_path(
        dataset=args.dataset,
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        image_name=args.image_name,
    )
    cube = np.load(image_path)
    disp_img = _display_image_for_cube(image_path, cube, args.jpg_dir)
    stage1_config = Stage1Config(
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    combo_results = _run_combo_results(
        cube=cube,
        combo_specs=combo_specs,
        best_param_map=best_param_map,
        stage1_config=stage1_config,
        coord_mode=args.coord_mode,
        image_pure_area_threshold=args.image_pure_area_threshold,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.dataset}_{image_path.stem}_stage2_threshold_triplet.png"
    render_stage2_triplet_figure(
        image_path=image_path,
        cube=cube,
        disp_img=disp_img,
        combo_specs=combo_specs,
        combo_results=combo_results,
        out_path=out_path,
    )
    print(f"Saved visualization to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
