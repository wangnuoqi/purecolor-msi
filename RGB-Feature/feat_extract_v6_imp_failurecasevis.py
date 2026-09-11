#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from feat_extract_v6_imp import (
    _dbscan_labels,
    _read_image_lossless,
    extract_patch_features,
)


def _largest_cluster_indices_by_area(labels: np.ndarray, patch_areas: np.ndarray) -> np.ndarray:
    cluster_ids = np.unique(labels[labels >= 0])
    if cluster_ids.size == 0:
        return np.empty((0,), dtype=int)

    best_idx = np.empty((0,), dtype=int)
    best_area = -1
    for cid in cluster_ids.tolist():
        idx = np.where(labels == cid)[0]
        area = int(patch_areas[idx].sum())
        if area > best_area:
            best_area = area
            best_idx = idx
    return best_idx


def _connected_components_from_adjacency(adj: np.ndarray) -> List[np.ndarray]:
    n = adj.shape[0]
    if n == 0:
        return []

    visited = np.zeros(n, dtype=bool)
    components: List[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.where(adj[u])[0]
            for v in nbrs.tolist():
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        components.append(np.asarray(comp, dtype=int))
    return components


def _drop_farthest_points_until_diameter_ok(
    points: np.ndarray,
    min_cluster_size: int,
    max_diameter: float,
) -> Tuple[np.ndarray, np.ndarray]:
    active = np.ones(points.shape[0], dtype=bool)
    dropped = np.zeros(points.shape[0], dtype=bool)
    if max_diameter <= 0.0:
        return np.where(active)[0], np.where(dropped)[0]

    while True:
        active_idx = np.where(active)[0]
        if active_idx.size == 0:
            return active_idx, np.where(dropped)[0]
        if active_idx.size < min_cluster_size:
            return np.empty((0,), dtype=int), np.where(dropped)[0]

        active_points = points[active_idx]
        dmat = np.linalg.norm(active_points[:, None, :] - active_points[None, :, :], axis=2)
        farthest_flat = int(np.argmax(dmat))
        i_local, j_local = np.unravel_index(farthest_flat, dmat.shape)
        max_dist = float(dmat[i_local, j_local])
        if max_dist <= max_diameter:
            return active_idx, np.where(dropped)[0]

        if active_idx.size - 2 < min_cluster_size:
            return np.empty((0,), dtype=int), np.where(dropped)[0]

        active[active_idx[i_local]] = False
        active[active_idx[j_local]] = False
        dropped[active_idx[i_local]] = True
        dropped[active_idx[j_local]] = True


def _refine_only_largest_raw_cluster_no_chain(
    points: np.ndarray,
    patch_areas: np.ndarray,
    dbscan_eps: float,
    dbscan_min_samples: int,
    refined_min_cluster_size: int,
    component_max_diameter: float,
) -> Tuple[np.ndarray, np.ndarray]:
    raw_labels = _dbscan_labels(points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    refined_labels = np.full(points.shape[0], -1, dtype=int)

    raw_largest_idx = _largest_cluster_indices_by_area(raw_labels, patch_areas)
    if raw_largest_idx.size < refined_min_cluster_size:
        return raw_labels, refined_labels

    keep_local = np.arange(raw_largest_idx.size, dtype=int)
    if component_max_diameter > 0.0:
        keep_local, _ = _drop_farthest_points_until_diameter_ok(
            points=points[raw_largest_idx],
            min_cluster_size=refined_min_cluster_size,
            max_diameter=component_max_diameter,
        )

    if keep_local.size < refined_min_cluster_size:
        return raw_labels, refined_labels

    keep_idx = raw_largest_idx[keep_local]
    refined_labels[keep_idx] = 0

    return raw_labels, refined_labels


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


def _draw_patch_overlay(
    img: np.ndarray,
    grid_size: int,
    selected_patch_ids: Sequence[int],
    out_path: Path,
    overlay_title: str,
    patch_color: str = "#d62828",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    h, w = img.shape[:2]
    ys = np.linspace(0, h, grid_size + 1, dtype=int)
    xs = np.linspace(0, w, grid_size + 1, dtype=int)

    fig = plt.figure(figsize=(7.0, 6.2), dpi=180)
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(img)

    for y in ys:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in xs:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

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
            facecolor=patch_color,
            alpha=0.28,
        )
        ax.add_patch(rect)

    ax.set_title(overlay_title)
    ax.set_axis_off()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _draw_overlay_with_imp_clusters(
    img: np.ndarray,
    grid_size: int,
    selected_patch_ids: Sequence[int],
    mean_points: np.ndarray,
    out_path: Path,
    overlay_title: str,
    dbscan_eps: float,
    dbscan_min_samples: int,
    refined_min_cluster_size: int,
    component_max_diameter: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    h, w = img.shape[:2]
    ys = np.linspace(0, h, grid_size + 1, dtype=int)
    xs = np.linspace(0, w, grid_size + 1, dtype=int)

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

    ax_scatter = fig.add_subplot(1, 2, 2)
    selected_idx = np.asarray(sorted(set(int(x) for x in selected_patch_ids)), dtype=int)
    if selected_idx.size > 0:
        selected_points = mean_points[selected_idx]
        ax_scatter.scatter(
            selected_points[:, 0],
            selected_points[:, 1],
            s=16,
            alpha=0.80,
            color="#d62828",
            label=f"visualized patch set (n={selected_idx.size})",
        )

    ax_scatter.set_xlabel("r = R/(R+G+B)")
    ax_scatter.set_ylabel("g = G/(R+G+B)")
    ax_scatter.set_title(
        "Visualized Patch Set on patch mean rg "
        f"(db_eps={dbscan_eps:.4f}, min={dbscan_min_samples}, "
        f"refine_min={refined_min_cluster_size}, "
        f"diam={component_max_diameter:.4f})"
    )
    ax_scatter.grid(True, linestyle="--", linewidth=0.35, alpha=0.35)
    ax_scatter.set_xlim(0.0, 1.0)
    ax_scatter.set_ylim(0.0, 1.0)
    if selected_idx.size > 0:
        ax_scatter.legend(loc="best", fontsize=7)

    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _compute_imp_metrics_local(
    patch_feats: Sequence,
    grid_size: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
    refined_min_cluster_size: int,
    component_max_diameter: float,
) -> Dict:
    mean_points = np.asarray([x.mean_rg for x in patch_feats], dtype=np.float64)
    median_points = np.asarray([x.median_rg for x in patch_feats], dtype=np.float64)
    patch_areas = np.asarray([x.area for x in patch_feats], dtype=np.int64)

    labels_mean_raw, labels_mean = _refine_only_largest_raw_cluster_no_chain(
        points=mean_points,
        patch_areas=patch_areas,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
    )
    labels_median_raw, labels_median = _refine_only_largest_raw_cluster_no_chain(
        points=median_points,
        patch_areas=patch_areas,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        refined_min_cluster_size=refined_min_cluster_size,
        component_max_diameter=component_max_diameter,
    )

    idx_mean_raw = _largest_cluster_indices_by_area(labels_mean_raw, patch_areas)
    idx_median_raw = _largest_cluster_indices_by_area(labels_median_raw, patch_areas)
    idx_mean = _largest_cluster_indices_by_area(labels_mean, patch_areas)
    idx_median = _largest_cluster_indices_by_area(labels_median, patch_areas)

    union_idx = sorted(set(idx_mean.tolist()) & set(idx_median.tolist()))
    total_area = int(patch_areas.sum())
    union_area = int(patch_areas[np.asarray(union_idx, dtype=int)].sum()) if union_idx else 0
    largest_union_cc_patch_ids, largest_union_cc_area = _largest_connected_component_patch_ids(
        selected_patch_ids=union_idx,
        patch_areas=patch_areas,
        grid_size=grid_size,
    )

    return {
        "mean_points": mean_points,
        "raw_largest_patch_ids_mean": idx_mean_raw.tolist(),
        "raw_largest_patch_ids_median": idx_median_raw.tolist(),
        "largest_patch_ids_mean": idx_mean.tolist(),
        "largest_patch_ids_median": idx_median.tolist(),
        "union_patch_ids": union_idx,
        "union_area_ratio": float(union_area / max(total_area, 1)),
        "largest_union_cluster_area_ratio": float(largest_union_cc_area / max(total_area, 1)),
        "largest_connected_cluster_patch_ids": largest_union_cc_patch_ids,
    }


def _read_eval_failures(
    per_image_csv: Path,
    gt_label: str,
    pred_label: str,
) -> List[Dict[str, str]]:
    with per_image_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return [
        row
        for row in rows
        if row.get("gt_label") == gt_label and row.get("pred_label") == pred_label
    ]


def _load_eval_summary(summary_json: Path) -> Dict:
    return json.loads(summary_json.read_text(encoding="utf-8"))


def _resolve_image_path(row: Dict[str, str], eval_summary: Dict) -> Path | None:
    raw_path = Path(row["image_path"])
    if raw_path.is_file():
        return raw_path

    input_dir = Path(str(eval_summary.get("input_dir", "")))
    candidate = input_dir / row["image_name"]
    if candidate.is_file():
        return candidate

    if input_dir.is_dir():
        matches = list(input_dir.rglob(row["image_name"]))
        if matches:
            return matches[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize feat_extract_v6_imp failure cases for a chosen gt/pred pair based on the "
            "existing eval outputs under purecolor-vis/v6_imp."
        )
    )
    parser.add_argument(
        "--eval_csv",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/moduleV6_imp_eval_per_image.csv"),
        help="Per-image eval CSV produced by feat_extract_v6_imp_eval.py.",
    )
    parser.add_argument(
        "--eval_summary_json",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/moduleV6_imp_eval_summary.json"),
        help="Eval summary JSON produced by feat_extract_v6_imp_eval.py.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for failure-case visualization outputs.",
    )
    parser.add_argument("--gt_label", type=str, default="pure", help="Ground-truth label to visualize.")
    parser.add_argument("--pred_label", type=str, default="mix", help="Predicted label to visualize.")
    parser.add_argument("--max_cases", type=int, default=0, help="Only visualize first N failure cases.")
    args = parser.parse_args()

    if not args.eval_csv.is_file():
        raise FileNotFoundError(f"--eval_csv not found: {args.eval_csv}")
    if not args.eval_summary_json.is_file():
        raise FileNotFoundError(f"--eval_summary_json not found: {args.eval_summary_json}")
    if args.max_cases < 0:
        raise ValueError("--max_cases must be >= 0")
    if args.gt_label not in {"pure", "mix"}:
        raise ValueError("--gt_label must be one of: pure, mix")
    if args.pred_label not in {"pure", "mix"}:
        raise ValueError("--pred_label must be one of: pure, mix")

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(
            f"/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/v6_imp/"
            f"gt_{args.gt_label}_pred_{args.pred_label}"
        )
    )

    eval_summary = _load_eval_summary(args.eval_summary_json)
    params = eval_summary.get("params", {})
    decision_threshold = float(eval_summary.get("decision_threshold", 0.6))

    failures = _read_eval_failures(
        per_image_csv=args.eval_csv,
        gt_label=args.gt_label,
        pred_label=args.pred_label,
    )
    if args.max_cases > 0:
        failures = failures[: args.max_cases]
    if not failures:
        raise RuntimeError(
            f"No gt={args.gt_label} and pred={args.pred_label} failure cases found."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, object]] = []

    for idx, row in enumerate(failures, start=1):
        image_path = _resolve_image_path(row, eval_summary)
        if image_path is None:
            continue

        img = _read_image_lossless(image_path)
        patch_feats = extract_patch_features(
            img=img,
            grid_size=int(params["grid_size"]),
            brightness_low_percentile=float(params["brightness_low_percentile"]),
            brightness_high_percentile=float(params["brightness_high_percentile"]),
            min_valid_ratio=float(params["min_valid_ratio"]),
            min_valid_pixels=int(params["min_valid_pixels"]),
        )
        result = _compute_imp_metrics_local(
            patch_feats=patch_feats,
            grid_size=int(params["grid_size"]),
            dbscan_eps=float(params["dbscan_eps"]),
            dbscan_min_samples=int(params["dbscan_min_samples"]),
            refined_min_cluster_size=int(params["refined_min_cluster_size"]),
            component_max_diameter=float(params["component_max_diameter"]),
        )

        stem = image_path.stem
        union_img_path = output_dir / f"{stem}_union_patch_set.png"
        overlay_img_path = output_dir / f"{stem}_largest_cluster_overlay.png"
        title_prefix = f"GT={args.gt_label} Pred={args.pred_label}"

        _draw_patch_overlay(
            img=img,
            grid_size=int(params["grid_size"]),
            selected_patch_ids=result["union_patch_ids"],
            out_path=union_img_path,
            overlay_title=(
                f"{title_prefix} | union_ratio={result['union_area_ratio']:.4f}, "
                f"largest_cc_ratio={result['largest_union_cluster_area_ratio']:.4f}"
            ),
            patch_color="#d62828",
        )
        _draw_overlay_with_imp_clusters(
            img=img,
            grid_size=int(params["grid_size"]),
            selected_patch_ids=result["union_patch_ids"],
            mean_points=result["mean_points"],
            out_path=overlay_img_path,
            overlay_title=(
                f"{title_prefix} | union_ratio={result['union_area_ratio']:.4f}, "
                f"largest_cc_ratio={result['largest_union_cluster_area_ratio']:.4f}"
            ),
            dbscan_eps=float(params["dbscan_eps"]),
            dbscan_min_samples=int(params["dbscan_min_samples"]),
            refined_min_cluster_size=int(params["refined_min_cluster_size"]),
            component_max_diameter=float(params["component_max_diameter"]),
        )

        summary_rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "gt_label": row["gt_label"],
                "pred_label": row["pred_label"],
                "decision_threshold": decision_threshold,
                "largest_union_cluster_area_ratio_eval": float(row["largest_union_cluster_area_ratio"]),
                "largest_union_cluster_area_ratio_recomputed": float(result["largest_union_cluster_area_ratio"]),
                "union_area_ratio_recomputed": float(result["union_area_ratio"]),
                "union_count_recomputed": int(len(result["union_patch_ids"])),
                "largest_connected_cluster_patch_count": int(len(result["largest_connected_cluster_patch_ids"])),
                "union_patch_set_image": str(union_img_path),
                "largest_cluster_overlay_image": str(overlay_img_path),
            }
        )

        if idx % 25 == 0 or idx == len(failures):
            print(f"visualized {idx}/{len(failures)}")

    summary_stem = f"gt_{args.gt_label}_pred_{args.pred_label}_summary"
    summary_json = output_dir / f"{summary_stem}.json"
    summary_csv = output_dir / f"{summary_stem}.csv"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)
    if summary_rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for row in summary_rows:
                writer.writerow(row)

    print("[Done]")
    print(f"  failure_cases={len(summary_rows)}")
    print(f"  output_dir={output_dir}")
    print(f"  summary_json={summary_json}")
    print(f"  summary_csv={summary_csv}")


if __name__ == "__main__":
    main()
