#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  python3 /mnt/d/nuoqi/Pure-Color/RGB-Feature/
#   feat_extract_v4_moduleA_failurecase_vis.py \
#     --input /mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test/
#   pure/1004_fabric_0204.png

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from feat_extract_v5 import (
    _complete_linkage_labels,
    extract_patch_features,
    process_single_image,
    _read_image_lossless,
)


def _largest_connected_component_patch_ids(
    selected_patch_ids: Sequence[int],
    patch_areas: np.ndarray,
    grid_size: int,
) -> Tuple[List[int], int]:
    if not selected_patch_ids:
        return [], 0

    mask = np.zeros((grid_size, grid_size), dtype=bool)
    for pid in selected_patch_ids:
        gy = pid // grid_size
        gx = pid % grid_size
        mask[gy, gx] = True

    visited = np.zeros_like(mask, dtype=bool)
    best_area = 0
    best_component: List[int] = []

    for y in range(grid_size):
        for x in range(grid_size):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            component: List[int] = []
            area = 0

            while stack:
                cy, cx = stack.pop()
                pid = cy * grid_size + cx
                component.append(pid)
                area += int(patch_areas[pid])

                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < grid_size and 0 <= nx < grid_size and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            if area > best_area:
                best_area = area
                best_component = component

    return sorted(best_component), best_area


def _draw_overlay_with_complete_linkage(
    img: np.ndarray,
    grid_size: int,
    selected_patch_ids: Sequence[int],
    mean_points: np.ndarray,
    complete_dist_threshold: float,
    complete_min_cluster_size: int,
    out_path: Path,
    overlay_title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    h, w = img.shape[:2]
    ys = np.linspace(0, h, grid_size + 1, dtype=int)
    xs = np.linspace(0, w, grid_size + 1, dtype=int)

    labels = _complete_linkage_labels(
        mean_points,
        dist_threshold=complete_dist_threshold,
        min_cluster_size=complete_min_cluster_size,
    )
    valid_labels = sorted(int(x) for x in np.unique(labels) if int(x) >= 0)
    cmap = plt.get_cmap("tab20", max(1, len(valid_labels)))
    color_map = {lb: cmap(i) for i, lb in enumerate(valid_labels)}

    fig = plt.figure(figsize=(13.5, 6.2), dpi=180)
    ax_overlay = fig.add_subplot(1, 2, 1)
    ax_overlay.imshow(img)

    for y in ys:
        ax_overlay.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in xs:
        ax_overlay.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    for pid in selected_patch_ids:
        gy = pid // grid_size
        gx = pid % grid_size
        y0, y1 = int(ys[gy]), int(ys[gy + 1])
        x0, x1 = int(xs[gx]), int(xs[gx + 1])
        rect = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            linewidth=0.0,
            edgecolor="none",
            facecolor="#d62828",
            alpha=0.28,
        )
        ax_overlay.add_patch(rect)

    ax_overlay.set_title(overlay_title)
    ax_overlay.set_axis_off()

    ax_dbscan = fig.add_subplot(1, 2, 2)
    for lb in valid_labels:
        idx = np.where(labels == lb)[0]
        points = mean_points[idx]
        ax_dbscan.scatter(
            points[:, 0],
            points[:, 1],
            s=10,
            alpha=0.75,
            color=color_map[lb],
            label=f"cluster {lb} (n={len(idx)})",
        )

    noise_idx = np.where(labels == -1)[0]
    if noise_idx.size > 0:
        noise_points = mean_points[noise_idx]
        ax_dbscan.scatter(
            noise_points[:, 0],
            noise_points[:, 1],
            s=10,
            alpha=0.45,
            color="#9e9e9e",
            marker="x",
            label=f"noise (n={noise_idx.size})",
        )

    ax_dbscan.set_xlabel("r = R/(R+G+B)")
    ax_dbscan.set_ylabel("g = G/(R+G+B)")
    ax_dbscan.set_title(
        "Complete-Linkage on patch mean rg "
        f"(dist_th={complete_dist_threshold:.4f}, min_cluster_size={complete_min_cluster_size})"
    )
    ax_dbscan.grid(True, linestyle="--", linewidth=0.35, alpha=0.35)
    ax_dbscan.set_xlim(0.0, 1.0)
    ax_dbscan.set_ylim(0.0, 1.0)
    ax_dbscan.legend(loc="best", fontsize=7)

    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_single_image_visualization(
    image_path: Path,
    output_dir: Path,
    grid_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    complete_dist_threshold: float,
    complete_min_cluster_size: int,
    decision_threshold: float,
) -> Dict:
    img = _read_image_lossless(image_path)

    patch_feats = extract_patch_features(
        img=img,
        grid_size=grid_size,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )
    patch_areas = np.asarray([x.area for x in patch_feats], dtype=np.int64)

    result = process_single_image(
        image_path=image_path,
        grid_size=grid_size,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
        complete_dist_threshold=complete_dist_threshold,
        complete_min_cluster_size=complete_min_cluster_size,
    )

    union_patch_ids = [int(x) for x in result.get("union_patch_ids", [])]
    largest_cc_patch_ids, largest_cc_area = _largest_connected_component_patch_ids(
        selected_patch_ids=union_patch_ids,
        patch_areas=patch_areas,
        grid_size=grid_size,
    )

    total_area = int(patch_areas.sum())
    largest_cc_area_ratio = float(largest_cc_area / max(total_area, 1))
    pred = "pure" if largest_cc_area_ratio >= decision_threshold else "mix"
    should_export = largest_cc_area_ratio > decision_threshold

    stem = image_path.stem
    cluster_img_path = output_dir / f"{stem}_largest_cluster_overlay.png"
    summary_json_path = output_dir / f"{stem}_moduleA_v5_vis_summary.json"
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)

    summary = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "prediction": pred,
        "exported": bool(should_export),
        "export_rule": "largest_union_cluster_area_ratio > decision_threshold",
        "decision_threshold": float(decision_threshold),
        "largest_union_cluster_area_ratio": float(result["largest_union_cluster_area_ratio"]),
        "largest_union_cluster_area_ratio_recomputed": largest_cc_area_ratio,
        "union_area_ratio": float(result["union_area_ratio"]),
        "union_count": int(result["union_count"]),
        "largest_connected_cluster_patch_count": int(len(largest_cc_patch_ids)),
        "largest_connected_cluster_patch_ids": largest_cc_patch_ids,
        "grid_size": int(grid_size),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "min_valid_ratio": float(min_valid_ratio),
        "min_valid_pixels": int(min_valid_pixels),
        "complete_dist_threshold": float(complete_dist_threshold),
        "complete_min_cluster_size": int(complete_min_cluster_size),
        "largest_cluster_overlay_image": str(cluster_img_path) if should_export else "",
        "summary_json": str(summary_json_path),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    if should_export:
        _draw_overlay_with_complete_linkage(
            img=img,
            grid_size=grid_size,
            selected_patch_ids=largest_cc_patch_ids,
            mean_points=mean_points,
            complete_dist_threshold=complete_dist_threshold,
            complete_min_cluster_size=complete_min_cluster_size,
            out_path=cluster_img_path,
            overlay_title=f"Largest Intersection Connected Cluster (ratio={largest_cc_area_ratio:.4f})",
        )
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize ModuleA result for a single image: output area ratio and a combined "
            "figure with largest union connected-cluster overlay + complete-linkage cluster plot."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to one input image.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v5/test_result/mixtest-failurecase"),
        help="Directory for visualization outputs.",
    )
##############################################################
    # Keep defaults aligned with feat_extract_v5.py.
    parser.add_argument("--grid_size", type=int, default=20)
    parser.add_argument("--brightness_low_percentile", type=float, default=5.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument("--complete_dist_threshold", type=float, default=0.1)
    parser.add_argument("--complete_min_cluster_size", type=int, default=2)
    parser.add_argument("--decision_threshold", type=float, default=0)
    args = parser.parse_args()
#############################################################
    if not args.input.is_file():
        raise FileNotFoundError(f"--input image not found: {args.input}")
    if args.input.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        raise ValueError(f"Unsupported image suffix: {args.input.suffix}")
    if args.grid_size <= 0:
        raise ValueError("--grid_size must be > 0")
    if args.complete_dist_threshold <= 0:
        raise ValueError("--complete_dist_threshold must be > 0")
    if args.complete_min_cluster_size <= 0:
        raise ValueError("--complete_min_cluster_size must be > 0")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")
    if not (0.0 <= args.decision_threshold <= 1.0):
        raise ValueError("--decision_threshold must be in [0, 1]")

    out = run_single_image_visualization(
        image_path=args.input,
        output_dir=args.output_dir,
        grid_size=args.grid_size,
        brightness_low_percentile=args.brightness_low_percentile,
        brightness_high_percentile=args.brightness_high_percentile,
        min_valid_ratio=args.min_valid_ratio,
        min_valid_pixels=args.min_valid_pixels,
        complete_dist_threshold=args.complete_dist_threshold,
        complete_min_cluster_size=args.complete_min_cluster_size,
        decision_threshold=args.decision_threshold,
    )

    print("[Done]")
    print(f"  image={out['image_name']}")
    print(f"  prediction={out['prediction']}")
    print(f"  largest_union_cluster_area_ratio={out['largest_union_cluster_area_ratio']:.6f}")
    print(f"  threshold={out['decision_threshold']:.3f}")
    print(f"  exported={out['exported']}")
    if out["exported"]:
        print(f"  largest_cluster_overlay_image={out['largest_cluster_overlay_image']}")
        print(f"  summary_json={out['summary_json']}")
    else:
        print("  skipped_export: ratio is not greater than threshold")
        print(f"  summary_json={out['summary_json']}")


if __name__ == "__main__":
    main()
