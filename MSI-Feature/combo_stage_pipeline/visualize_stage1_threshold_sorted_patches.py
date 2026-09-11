#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from combo_pipeline_core import ComboSpec, Stage1Config, Stage1Result, normalize_cube, resolve_requested_paths  # noqa: E402
from combo_stage_pipeline import (  # noqa: E402
    load_combo_specs_from_selection_json,
    run_stage1_for_combo,
    run_stage1_for_combos,
)
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, sample_paths  # noqa: E402


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/vis_stage1_threshold_sorted"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize stage1-selected patches over the image and sorted patch thumbnails with threshold cutoff."
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--percentile", type=float, default=80.0)
    parser.add_argument("--group_size", type=int, default=3)
    parser.add_argument("--dataset", choices=("pure", "mix"), default="pure")
    parser.add_argument("--image_name", type=str, default=None)
    parser.add_argument("--combo_token", type=str, default=None)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--coord_mode", choices=("sum_ratio", "l2_sum_ratio", "l2_mean"), default="sum_ratio")
    parser.add_argument("--thumb_size", type=int, default=18)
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


def _pick_combo_spec(combo_specs: Sequence[ComboSpec], combo_token: Optional[str]) -> ComboSpec:
    if combo_token is None:
        return combo_specs[0]
    for combo_spec in combo_specs:
        if combo_spec.combo_token == combo_token:
            return combo_spec
    raise ValueError(f"combo_token={combo_token} not found in selection")


def _patch_thumb(disp_img: np.ndarray, bbox: Tuple[int, int, int, int], thumb_size: int) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    patch = disp_img[y0:y1, x0:x1, :]
    arr = np.rint(np.clip(patch, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    pil = pil.resize((thumb_size, thumb_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def build_sorted_patch_grid(
    disp_img: np.ndarray,
    stage1_result: Stage1Result,
    thumb_size: int,
    pad: int = 2,
) -> tuple[np.ndarray, int, Sequence[int]]:
    sorted_patch_ids = np.argsort(stage1_result.metrics, kind="stable").astype(int).tolist()
    selected_count = int(np.sum(np.asarray(stage1_result.metrics) < float(stage1_result.metric_threshold)))
    patch_count = len(sorted_patch_ids)
    ncols = max(1, int(np.ceil(np.sqrt(max(patch_count, 1)))))
    nrows = max(1, int(np.ceil(patch_count / ncols)))
    width = pad + ncols * (thumb_size + pad)
    height = pad + nrows * (thumb_size + pad)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for idx, patch_id in enumerate(sorted_patch_ids):
        bbox = stage1_result.patch_bboxes[patch_id]
        thumb = _patch_thumb(disp_img, bbox, thumb_size=thumb_size)
        row = idx // ncols
        col = idx % ncols
        x0 = pad + col * (thumb_size + pad)
        y0 = pad + row * (thumb_size + pad)
        canvas[y0 : y0 + thumb_size, x0 : x0 + thumb_size, :] = thumb
    if 0 < selected_count < patch_count:
        boundary_idx = selected_count
        row = boundary_idx // ncols
        col = boundary_idx % ncols
        line_x = pad + col * (thumb_size + pad) - max(1, pad // 2)
        y0 = pad + row * (thumb_size + pad)
        y1 = min(y0 + thumb_size, height)
        x_start = max(line_x - 3, 0)
        x_end = min(line_x + 3, width)
        canvas[y0:y1, x_start:x_end, 0] = 220
        canvas[y0:y1, x_start:x_end, 1:] = 30
        if boundary_idx < patch_count:
            box_x0 = pad + col * (thumb_size + pad)
            box_y0 = pad + row * (thumb_size + pad)
            box_x1 = min(box_x0 + thumb_size, width)
            box_y1 = min(box_y0 + thumb_size, height)
            canvas[max(box_y0 - 2, 0) : min(box_y0 + 2, height), box_x0:box_x1, 0] = 220
            canvas[max(box_y0 - 2, 0) : min(box_y0 + 2, height), box_x0:box_x1, 1:] = 30
            canvas[max(box_y1 - 2, 0) : min(box_y1 + 2, height), box_x0:box_x1, 0] = 220
            canvas[max(box_y1 - 2, 0) : min(box_y1 + 2, height), box_x0:box_x1, 1:] = 30
            canvas[box_y0:box_y1, max(box_x0 - 2, 0) : min(box_x0 + 2, width), 0] = 220
            canvas[box_y0:box_y1, max(box_x0 - 2, 0) : min(box_x0 + 2, width), 1:] = 30
            canvas[box_y0:box_y1, max(box_x1 - 2, 0) : min(box_x1 + 2, width), 0] = 220
            canvas[box_y0:box_y1, max(box_x1 - 2, 0) : min(box_x1 + 2, width), 1:] = 30
    return canvas, selected_count, sorted_patch_ids


def _draw_patch_grid(
    ax,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_ids: Sequence[int] | None = None,
) -> None:
    selected = set(int(v) for v in (selected_patch_ids or []))
    for patch_id, bbox in enumerate(patch_bboxes):
        x0, y0, x1, y1 = bbox
        is_selected = patch_id in selected
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#ef4444" if is_selected else "#d1d5db",
                linewidth=1.6 if is_selected else 0.45,
                alpha=0.95 if is_selected else 0.70,
            )
        )


def _selected_overlay_mask(
    image_shape: Tuple[int, int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_ids: Sequence[int],
) -> np.ndarray:
    mask = np.zeros(image_shape, dtype=bool)
    for patch_id in selected_patch_ids:
        x0, y0, x1, y1 = patch_bboxes[int(patch_id)]
        mask[y0:y1, x0:x1] = True
    return mask


def _rgba_overlay(mask: np.ndarray, color=(0.89, 0.10, 0.11), alpha: float = 0.34) -> np.ndarray:
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = 0.0
    overlay[mask, 3] = alpha
    return overlay


def render_stage1_triplet_figure(
    image_path: Path,
    disp_img: np.ndarray,
    combo_specs: Sequence[ComboSpec],
    stage1_results: Sequence[Stage1Result],
    out_path: Path,
    thumb_size: int = 18,
) -> Path:
    if len(combo_specs) != 3 or len(stage1_results) != 3:
        raise ValueError("render_stage1_triplet_figure expects exactly 3 combo specs/results")

    fig = plt.figure(figsize=(22, 10), dpi=180, constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[2.3, 1.0], width_ratios=[1.0, 1.0, 1.0, 1.0])

    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(disp_img)
    _draw_patch_grid(ax00, stage1_results[0].patch_bboxes)
    ax00.set_axis_off()

    ax10 = fig.add_subplot(gs[1, 0])
    ax10.axis("off")

    for idx, (_, stage1_result) in enumerate(zip(combo_specs, stage1_results), start=1):
        ax_top = fig.add_subplot(gs[0, idx])
        ax_top.imshow(disp_img)
        mask = _selected_overlay_mask(disp_img.shape[:2], stage1_result.patch_bboxes, stage1_result.selected_patch_ids)
        ax_top.imshow(_rgba_overlay(mask))
        _draw_patch_grid(ax_top, stage1_result.patch_bboxes, stage1_result.selected_patch_ids)
        ax_top.set_title(f"combo{idx}", fontsize=16, pad=6)
        ax_top.set_axis_off()

        ax_bottom = fig.add_subplot(gs[1, idx])
        strip, _, _ = build_sorted_patch_grid(
            disp_img=disp_img,
            stage1_result=stage1_result,
            thumb_size=max(thumb_size, 36),
        )
        ax_bottom.imshow(strip)
        ax_bottom.set_axis_off()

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
    if args.combo_token is not None:
        combo_spec = _pick_combo_spec(combo_specs, args.combo_token)
        combo_specs = [combo_spec]
        stage1_results = [
            run_stage1_for_combo(
                cube=cube,
                combo_spec=combo_spec,
                stage1_config=stage1_config,
                coord_mode=args.coord_mode,
            )
        ]
    else:
        combo_specs = list(combo_specs)
        stage1_results = run_stage1_for_combos(
            cube=cube,
            combo_specs=combo_specs,
            stage1_config=stage1_config,
            coord_mode=args.coord_mode,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if len(combo_specs) != 3:
        raise ValueError("This visualization expects exactly 3 combos from the selected structure.")
    out_path = args.output_dir / f"{args.dataset}_{image_path.stem}_stage1_threshold_triplet.png"
    render_stage1_triplet_figure(
        image_path=image_path,
        disp_img=disp_img,
        combo_specs=combo_specs,
        stage1_results=stage1_results,
        out_path=out_path,
        thumb_size=args.thumb_size,
    )
    print(f"Saved visualization to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
