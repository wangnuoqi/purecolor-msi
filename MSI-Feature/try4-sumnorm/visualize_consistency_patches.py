#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple
import math

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from consistency_analysis import threshold_map_from_rows
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR, SUMNORM_MODULE_PATH, sample_paths


DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_SEARCH_RESULTS = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try4/results/sep_threshold_search_results.json")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try4/consistency_overlay_results")


def load_l2_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("visualize_consistency_sumnorm", SUMNORM_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def intersection_patch_ids(
    selected_patch_ids: Dict[str, Set[int]],
    combo_tokens: Sequence[str],
    min_combo_fraction: float = 1.0,
) -> Set[int]:
    if not combo_tokens:
        return set()
    if not (0.0 < min_combo_fraction <= 1.0):
        raise ValueError("min_combo_fraction must be in (0, 1].")
    min_votes = int(math.ceil(len(combo_tokens) * min_combo_fraction))
    vote_count: Dict[int, int] = {}
    for token in combo_tokens:
        for patch_id in selected_patch_ids[token]:
            vote_count[int(patch_id)] = vote_count.get(int(patch_id), 0) + 1
    return {patch_id for patch_id, count in vote_count.items() if count >= min_votes}


def mask_from_patch_ids(
    image_shape: Tuple[int, int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_ids: Set[int],
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    pixel_mask = np.zeros((h, w), dtype=bool)
    for idx in selected_patch_ids:
        x0, y0, x1, y1 = patch_bboxes[int(idx)]
        pixel_mask[y0:y1, x0:x1] = True
    return pixel_mask


def build_overlay_summary(
    image_name: str,
    dataset_label: str,
    combo_tokens: Sequence[str],
    intersection_ids: Set[int],
    patch_count: int,
) -> Dict[str, object]:
    ratio = float(len(intersection_ids) / patch_count) if patch_count > 0 else 0.0
    return {
        "image_name": image_name,
        "dataset": dataset_label,
        "combo_count": int(len(combo_tokens)),
        "intersection_patch_count": int(len(intersection_ids)),
        "patch_count": int(patch_count),
        "consistency_ratio": ratio,
        "combo_tokens": list(combo_tokens),
    }


def display_image_for_array(mod, array_path: Path, cube: np.ndarray, jpg_dir: Path) -> np.ndarray:
    disp_img = mod._load_display_image(array_path=array_path, jpg_dir=jpg_dir, target_hw=cube.shape[:2])
    if disp_img is not None:
        return disp_img
    rgb = cube[..., :3]
    return mod._normalize_for_display(rgb)


def selected_patch_ids_for_combo(metrics: np.ndarray, threshold: float) -> Set[int]:
    idx = np.where(metrics < threshold)[0]
    return {int(v) for v in idx.tolist()}


def plane_spread_metric(mod, pixels: np.ndarray) -> float:
    if pixels.shape[0] == 0:
        return 0.0
    data = pixels.astype(np.float64, copy=False)
    eps = 1e-12
    denom = data.sum(axis=1, keepdims=True)
    safe = np.where(np.abs(denom) > eps, denom, 1.0)
    chroma = data / safe
    chroma[np.abs(denom[:, 0]) <= eps] = 0.0
    u, v = mod._fixed_plane_basis()
    proj_u = chroma @ u
    proj_v = np.abs(chroma @ v)
    q10_u = float(np.percentile(proj_u, 10.0))
    q90_u = float(np.percentile(proj_u, 90.0))
    q10_v = float(np.percentile(proj_v, 10.0))
    q90_v = float(np.percentile(proj_v, 90.0))
    return float((q90_u - q10_u) + (q90_v - q10_v))


def draw_grid_lines(ax, patch_bboxes: Sequence[Tuple[int, int, int, int]], image_shape: Tuple[int, int]) -> None:
    h, w = int(image_shape[0]), int(image_shape[1])
    y_edges = sorted({0, h} | {int(b[1]) for b in patch_bboxes} | {int(b[3]) for b in patch_bboxes})
    x_edges = sorted({0, w} | {int(b[0]) for b in patch_bboxes} | {int(b[2]) for b in patch_bboxes})
    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.45, alpha=0.9)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.45, alpha=0.9)


def aggregate_patch_metrics(
    metrics_by_combo: Dict[str, np.ndarray],
    combo_tokens: Sequence[str],
    selected_patch_ids: Set[int],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for patch_id in sorted(selected_patch_ids):
        values = [float(metrics_by_combo[token][patch_id]) for token in combo_tokens]
        rows.append({"patch_id": int(patch_id), "metric": float(np.mean(values))})
    rows.sort(key=lambda item: (float(item["metric"]), int(item["patch_id"])))
    return rows


def render_sorted_patch_figure(
    original_img: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    sorted_patch_rows: Sequence[Dict[str, float]],
):
    if not sorted_patch_rows:
        return np.ones((32, 32, 3), dtype=np.float32), []

    tile_h = max(int(b[3] - b[1]) for b in patch_bboxes)
    tile_w = max(int(b[2] - b[0]) for b in patch_bboxes)
    n_items = len(sorted_patch_rows)
    n_cols = int(np.ceil(np.sqrt(n_items)))
    n_rows = int(np.ceil(n_items / max(n_cols, 1)))
    montage = np.ones((n_rows * tile_h, n_cols * tile_w, 3), dtype=np.float32)

    labels: List[Dict[str, float]] = []
    for rank, row in enumerate(sorted_patch_rows):
        patch_id = int(row["patch_id"])
        x0, y0, x1, y1 = patch_bboxes[patch_id]
        patch = original_img[y0:y1, x0:x1, :3]
        ph, pw = patch.shape[:2]
        top = (rank // n_cols) * tile_h
        left = (rank % n_cols) * tile_w
        montage[top:top + ph, left:left + pw] = patch
        labels.append(
            {
                "rank": float(rank),
                "patch_id": float(patch_id),
                "x": float(left),
                "y": float(top),
                "w": float(pw),
                "h": float(ph),
                "metric": float(row["metric"]),
            }
        )
    return montage, labels


def render_overlay_figure(
    original_img: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    pixel_mask: np.ndarray,
    sorted_patch_rows: Sequence[Dict[str, float]],
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title("Original")
    axes[0, 0].set_axis_off()

    axes[0, 1].imshow(original_img)
    draw_grid_lines(axes[0, 1], patch_bboxes, original_img.shape[:2])
    axes[0, 1].set_title("Sliding Grid")
    axes[0, 1].set_axis_off()

    axes[1, 0].imshow(original_img)
    draw_grid_lines(axes[1, 0], patch_bboxes, original_img.shape[:2])
    if pixel_mask.any():
        axes[1, 0].imshow(np.dstack([pixel_mask.astype(np.float32), np.zeros_like(pixel_mask, dtype=np.float32), np.zeros_like(pixel_mask, dtype=np.float32), pixel_mask.astype(np.float32) * 0.30]))
    axes[1, 0].set_title(title)
    axes[1, 0].set_axis_off()

    montage, labels = render_sorted_patch_figure(original_img, patch_bboxes, sorted_patch_rows)
    axes[1, 1].imshow(montage)
    for item in labels:
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["w"])
        h = float(item["h"])
        axes[1, 1].plot([x, x + w, x + w, x, x], [y, y, y + h, y + h, y], color="#c1121f", linewidth=1.2, alpha=0.95)
        axes[1, 1].text(
            x + 1.0,
            y + 4.0,
            f"{int(item['rank'])}:{int(item['patch_id'])} {item['metric']:.2f}",
            color="#f8f9fa",
            fontsize=5.0,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.56), "edgecolor": "none", "pad": 0.32},
        )
    axes[1, 1].set_title("Sorted Consistency Patches")
    axes[1, 1].set_axis_off()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def visualize_dataset(
    mod,
    paths: Sequence[Path],
    dataset_label: str,
    combo_thresholds: Dict[str, float],
    jpg_dir: Path,
    output_dir: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    min_combo_fraction: float,
) -> List[Dict[str, object]]:
    combo_tokens = list(combo_thresholds.keys())
    combo_triplets = {token: tuple(int(ch) for ch in token) for token in combo_tokens}
    summaries: List[Dict[str, object]] = []

    for path in paths:
        cube = np.load(path)
        cube_norm = mod._normalize_cube(cube)
        patch_bboxes: List[Tuple[int, int, int, int]] | None = None
        selected_by_combo: Dict[str, Set[int]] = {}
        metrics_by_combo: Dict[str, np.ndarray] = {}

        for token in combo_tokens:
            combo = combo_triplets[token]
            cube_3ch = cube_norm[..., [ch - 1 for ch in combo]]
            h, w = cube_3ch.shape[:2]
            ys = mod._sliding_positions(h, win_h, stride_h)
            xs = mod._sliding_positions(w, win_w, stride_w)
            metrics: List[float] = []
            bboxes: List[Tuple[int, int, int, int]] = []
            for y0 in ys:
                for x0 in xs:
                    y0i = int(y0)
                    x0i = int(x0)
                    y1 = min(y0i + win_h, h)
                    x1 = min(x0i + win_w, w)
                    patch = cube_3ch[y0i:y1, x0i:x1, :]
                    bboxes.append((x0i, y0i, x1, y1))
                    metrics.append(plane_spread_metric(mod, patch.reshape(-1, 3)))
            if patch_bboxes is None:
                patch_bboxes = bboxes
            metrics = np.asarray(metrics, dtype=np.float64)
            metrics_by_combo[token] = metrics
            selected_by_combo[token] = selected_patch_ids_for_combo(metrics, combo_thresholds[token])

        assert patch_bboxes is not None
        intersection_ids = intersection_patch_ids(selected_by_combo, combo_tokens, min_combo_fraction=min_combo_fraction)
        pixel_mask = mask_from_patch_ids(cube.shape[:2], patch_bboxes, intersection_ids)
        disp_img = display_image_for_array(mod, path, cube, jpg_dir)
        sorted_patch_rows = aggregate_patch_metrics(metrics_by_combo, combo_tokens, intersection_ids)
        patch_count = len(patch_bboxes)
        summary = build_overlay_summary(
            image_name=path.name,
            dataset_label=dataset_label,
            combo_tokens=combo_tokens,
            intersection_ids=intersection_ids,
            patch_count=patch_count,
        )
        summaries.append(summary)
        render_overlay_figure(
            original_img=disp_img,
            patch_bboxes=patch_bboxes,
            pixel_mask=pixel_mask,
            sorted_patch_rows=sorted_patch_rows,
            title=f"Consistency Overlay | {dataset_label} | ratio={summary['consistency_ratio']:.3f} | intersection={summary['intersection_patch_count']}/{patch_count}",
            out_path=output_dir / dataset_label / path.stem,
        )
        print(f"[visualize:{dataset_label}] {path.name} -> ratio={summary['consistency_ratio']:.3f}", flush=True)

    return summaries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize top-1/3 consistency patches as translucent overlays on images.")
    parser.add_argument("--search_results", type=Path, default=DEFAULT_SEARCH_RESULTS)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=8)
    parser.add_argument("--num_mix", type=int, default=8)
    parser.add_argument("--min_combo_fraction", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    payload = json.loads(args.search_results.read_text(encoding="utf-8"))
    combo_thresholds = threshold_map_from_rows(payload["selected_combo_rows"])
    if not combo_thresholds:
        raise ValueError("No valid thresholds found in selected_combo_rows.")

    win_h = int(payload["win_h"])
    win_w = int(payload["win_w"])
    stride_h = int(payload["stride_h"])
    stride_w = int(payload["stride_w"])

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    mod = load_l2_module()

    pure_summaries = visualize_dataset(
        mod=mod,
        paths=pure_paths,
        dataset_label="pure",
        combo_thresholds=combo_thresholds,
        jpg_dir=args.jpg_dir,
        output_dir=args.output_dir,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        min_combo_fraction=args.min_combo_fraction,
    )
    mix_summaries = visualize_dataset(
        mod=mod,
        paths=mix_paths,
        dataset_label="mix",
        combo_thresholds=combo_thresholds,
        jpg_dir=args.jpg_dir,
        output_dir=args.output_dir,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        min_combo_fraction=args.min_combo_fraction,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "overlay_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "search_results": str(args.search_results),
                "combo_count": len(combo_thresholds),
                "min_combo_fraction": float(args.min_combo_fraction),
                "combo_thresholds": combo_thresholds,
                "pure_images": pure_summaries,
                "mix_images": mix_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
