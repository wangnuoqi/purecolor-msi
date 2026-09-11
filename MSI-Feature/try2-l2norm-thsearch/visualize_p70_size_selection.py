#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import math
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, L2_MODULE_PATH, sample_paths
from visualize_consistency_patches import (
    build_overlay_summary,
    display_image_for_array,
    draw_grid_lines,
    intersection_patch_ids,
    mask_from_patch_ids,
    selected_patch_ids_for_combo,
)


DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/p70_size_selection_results"
)


def resolve_requested_paths(root: Path, requested_names: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    for raw_name in requested_names:
        name = str(raw_name).strip()
        if not name:
            continue
        matches = sorted(root.glob(f"{name}*.npy"))
        if not matches:
            raise ValueError(f"No .npy file found in {root} for requested sample: {name}")
        if len(matches) > 1:
            raise ValueError(
                f"Multiple .npy files found in {root} for requested sample: {name} -> "
                f"{[path.name for path in matches]}"
            )
        resolved.append(matches[0])
    return resolved


def load_l2_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("visualize_p70_size_l2", L2_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rgba_overlay(mask: np.ndarray, color: Tuple[float, float, float], alpha: float = 0.30) -> np.ndarray:
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = 0.0
    overlay[mask, 3] = alpha
    return overlay


def _render_size_vote_figure(
    original_img: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    combo_selected_masks: Sequence[Tuple[str, np.ndarray]],
    vote_mask: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    n_panels = len(combo_selected_masks) + 1
    ncols = 2 if n_panels <= 4 else 3
    nrows = int(math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.0 * nrows))
    axes_arr = np.atleast_2d(axes)
    palette = [
        (0.121, 0.466, 0.705),
        (1.000, 0.498, 0.054),
        (0.173, 0.627, 0.173),
        (0.839, 0.153, 0.157),
    ]

    panel_idx = 0
    for combo_idx, (combo_token, mask) in enumerate(combo_selected_masks):
        ax = axes_arr[panel_idx // ncols, panel_idx % ncols]
        ax.imshow(original_img)
        draw_grid_lines(ax, patch_bboxes, original_img.shape[:2])
        ax.imshow(_rgba_overlay(mask, palette[combo_idx % len(palette)], alpha=0.30))
        ax.set_title(f"combo {combo_token}")
        ax.set_axis_off()
        panel_idx += 1

    ax = axes_arr[panel_idx // ncols, panel_idx % ncols]
    ax.imshow(original_img)
    draw_grid_lines(ax, patch_bboxes, original_img.shape[:2])
    ax.imshow(_rgba_overlay(vote_mask, (1.0, 0.0, 0.0), alpha=0.30))
    ax.set_title("vote result")
    ax.set_axis_off()
    panel_idx += 1

    while panel_idx < nrows * ncols:
        ax = axes_arr[panel_idx // ncols, panel_idx % ncols]
        ax.set_axis_off()
        panel_idx += 1

    fig.suptitle(title, fontsize=14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def extract_size_configs_for_percentile(payload: Dict[str, object], percentile: float) -> List[Dict[str, object]]:
    for row in payload["percentile_rows"]:
        if np.isclose(float(row["percentile"]), float(percentile)):
            out = []
            for size_row in row["size_rows"]:
                group_size = int(size_row["group_size"])
                if group_size not in (3, 4):
                    continue
                selected = size_row["selected_structure"]
                thresholds = [float(v) for v in selected["threshold_values"]]
                min_combo_fraction = 2.0 / 3.0 if group_size == 3 else 3.0 / 4.0
                out.append(
                    {
                        "group_size": group_size,
                        "combo_tokens": list(selected["combo_tokens"]),
                        "combo_channels": list(selected["combo_channels"]),
                        "threshold_values": thresholds,
                        "mean_threshold": float(np.mean(thresholds)) if thresholds else 0.0,
                        "min_combo_fraction": float(min_combo_fraction),
                    }
                )
            out.sort(key=lambda item: int(item["group_size"]))
            return out
    raise ValueError(f"Percentile {percentile} not found in selection payload.")


def visualize_dataset_for_size_configs(
    mod,
    paths: Sequence[Path],
    dataset_label: str,
    size_configs: Sequence[Dict[str, object]],
    jpg_dir: Path,
    output_dir: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    for path in paths:
        cube = np.load(path)
        cube_norm = mod._normalize_cube(cube)
        disp_img = display_image_for_array(mod, path, cube, jpg_dir)
        for cfg in size_configs:
            combo_tokens = list(cfg["combo_tokens"])
            combo_triplets = {token: tuple(int(ch) for ch in token) for token in combo_tokens}
            patch_bboxes: List[Tuple[int, int, int, int]] | None = None
            selected_by_combo: Dict[str, Set[int]] = {}
            metrics_by_combo: Dict[str, np.ndarray] = {}
            selected_masks: List[Tuple[str, np.ndarray]] = []

            for token in combo_tokens:
                combo = combo_triplets[token]
                cube_3ch = cube_norm[..., [ch - 1 for ch in combo]]
                patch_feats = mod._extract_patch_features(
                    cube_3ch=cube_3ch,
                    win_h=win_h,
                    win_w=win_w,
                    stride_h=stride_h,
                    stride_w=stride_w,
                )
                if patch_bboxes is None:
                    patch_bboxes = [feat.bbox for feat in patch_feats]
                metrics = np.asarray([feat.metric for feat in patch_feats], dtype=np.float64)
                metrics_by_combo[token] = metrics
                selected_ids = selected_patch_ids_for_combo(metrics, float(cfg["mean_threshold"]))
                selected_by_combo[token] = selected_ids

            assert patch_bboxes is not None
            vote_ids = intersection_patch_ids(
                selected_by_combo,
                combo_tokens,
                min_combo_fraction=float(cfg["min_combo_fraction"]),
            )
            vote_mask = mask_from_patch_ids(cube.shape[:2], patch_bboxes, vote_ids)
            for token in combo_tokens:
                selected_masks.append(
                    (
                        token,
                        mask_from_patch_ids(cube.shape[:2], patch_bboxes, selected_by_combo[token]),
                    )
                )
            patch_count = len(patch_bboxes)
            summary = build_overlay_summary(
                image_name=path.name,
                dataset_label=dataset_label,
                combo_tokens=combo_tokens,
                intersection_ids=vote_ids,
                patch_count=patch_count,
            )
            summary["group_size"] = int(cfg["group_size"])
            summary["combo_channels"] = list(cfg["combo_channels"])
            summary["threshold_values"] = list(cfg["threshold_values"])
            summary["mean_threshold"] = float(cfg["mean_threshold"])
            summary["min_combo_fraction"] = float(cfg["min_combo_fraction"])
            summaries.append(summary)

            title = (
                f"p70 size={cfg['group_size']} | mean_thr={cfg['mean_threshold']:.4f} | "
                f"vote_ratio={summary['consistency_ratio']:.3f} | selected={summary['intersection_patch_count']}/{patch_count}"
            )
            out_path = output_dir / f"size_{int(cfg['group_size'])}" / dataset_label / path.stem
            _render_size_vote_figure(
                original_img=disp_img,
                patch_bboxes=patch_bboxes,
                combo_selected_masks=selected_masks,
                vote_mask=vote_mask,
                title=title,
                out_path=out_path,
            )
    return summaries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize p70 selected combo structures using size-level mean thresholds on patch Q90(theta)."
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--percentile", type=float, default=70.0)
    parser.add_argument("--num_pure", type=int, default=8)
    parser.add_argument("--num_mix", type=int, default=8)
    parser.add_argument("--pure_names", nargs="*", default=None)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    payload = json.loads(args.selection_json.read_text(encoding="utf-8"))
    size_configs = extract_size_configs_for_percentile(payload, percentile=args.percentile)
    mod = load_l2_module()

    pure_paths = (
        resolve_requested_paths(args.pure_dir, args.pure_names)
        if args.pure_names
        else sample_paths(args.pure_dir, args.num_pure)
    )
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    if not pure_paths:
        raise ValueError(f"No .npy files found in pure_dir: {args.pure_dir}")
    if not mix_paths:
        raise ValueError(f"No .npy files found in mix_dir: {args.mix_dir}")

    output_dir = args.output_dir / f"p{int(args.percentile)}"
    pure_rows = visualize_dataset_for_size_configs(
        mod=mod,
        paths=pure_paths,
        dataset_label="pure",
        size_configs=size_configs,
        jpg_dir=args.jpg_dir,
        output_dir=output_dir,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )
    mix_rows = visualize_dataset_for_size_configs(
        mod=mod,
        paths=mix_paths,
        dataset_label="mix",
        size_configs=size_configs,
        jpg_dir=args.jpg_dir,
        output_dir=output_dir,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
    )

    summary = {
        "percentile": float(args.percentile),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "size_configs": size_configs,
        "pure": pure_rows,
        "mix": mix_rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "p70_size_selection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
