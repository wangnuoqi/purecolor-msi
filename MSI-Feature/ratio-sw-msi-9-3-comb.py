#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


DEFAULT_INPUT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/test-data-blf")
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/vis/ratio-sw-msi-9-3-comb-multithreshold")
DEFAULT_CHANNEL_COMBOS = ("147", "258", "369")
DEFAULT_BRIGHT_REPORT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/vis/msi_range_issue_report.txt")
DEFAULT_SAVED_COMBO_THRESHOLDS = {
    "123": 1.025,
    "456": 1.005,
    "789": 1.005,
    "147": 1.006,
    "258": 1.01,
    "369": 1.01,
}


@dataclass
class PatchFeature:
    patch_id: int
    bbox: Tuple[int, int, int, int]
    q_ratio: float
    coord: np.ndarray


def _normalize_label(raw: str) -> Optional[str]:
    txt = str(raw).strip().lower()
    if txt.startswith("pure"):
        return "pure"
    if txt.startswith("mix"):
        return "mix"
    if txt == "0":
        return "pure"
    if txt == "1":
        return "mix"
    return None


def _infer_label_from_name(name: str) -> Optional[str]:
    stem = Path(name).stem.lower()
    if stem.startswith("pure-") or stem.startswith("pure_"):
        return "pure"
    if stem.startswith("mix-") or stem.startswith("mix_"):
        return "mix"
    return None


def _infer_label_from_path(path: Path) -> Optional[str]:
    for part in [path.name, path.parent.name]:
        inferred = _normalize_label(part)
        if inferred is not None:
            return inferred
    return None


def _parse_bright_file_exclusions(report_path: Optional[Path]) -> set[str]:
    if report_path is None or not report_path.exists():
        return set()

    excluded: set[str] = set()
    in_bright_section = False
    with report_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "All-bright files":
                in_bright_section = True
                continue
            if not in_bright_section:
                continue
            if not line:
                continue
            if line.startswith("Files with non-uint16 dtype") or line.startswith("Files with shape not [H, W, 9]"):
                break
            if line == "(none)":
                break
            filename = line.split("\t", 1)[0].strip()
            if filename.endswith(".npy"):
                excluded.add(filename)
    return excluded


def _collect_arrays(path: Path, max_images: int, random_sample: int, sample_seed: int, excluded_filenames: Optional[set[str]] = None) -> List[Path]:
    if path.is_file():
        return [path]

    array_paths = sorted([p for p in path.rglob("*.npy") if p.is_file()])
    if excluded_filenames:
        array_paths = [p for p in array_paths if p.name not in excluded_filenames]
    if random_sample > 0 and len(array_paths) > random_sample:
        rng = np.random.default_rng(sample_seed)
        keep_idx = sorted(rng.choice(len(array_paths), size=random_sample, replace=False).tolist())
        array_paths = [array_paths[idx] for idx in keep_idx]
    elif max_images > 0:
        array_paths = array_paths[:max_images]
    return array_paths


def _load_label_map(labels_csv: Optional[Path], array_paths: Sequence[Path]) -> Dict[str, str]:
    label_map: Dict[str, str] = {}
    name_set = {p.name for p in array_paths}

    if labels_csv is not None and labels_csv.exists():
        with labels_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fn = str(row.get("filename", "")).strip()
                if not fn or fn not in name_set:
                    continue
                cls_name = _normalize_label(row.get("class_name", ""))
                if cls_name is None:
                    cls_name = _normalize_label(row.get("label", ""))
                if cls_name is not None:
                    label_map[fn] = cls_name

    for path in array_paths:
        if path.name not in label_map:
            inferred = _infer_label_from_name(path.name)
            if inferred is None:
                inferred = _infer_label_from_path(path)
            if inferred is not None:
                label_map[path.name] = inferred

    return label_map


def _sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)

    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def _normalize_cube(cube: np.ndarray) -> np.ndarray:
    arr = cube.astype(np.float32, copy=False)
    if np.issubdtype(cube.dtype, np.integer):
        scale = 16383.0 if cube.dtype == np.uint16 else float(np.iinfo(cube.dtype).max)
    else:
        scale = float(np.nanmax(arr)) if arr.size else 1.0
        scale = 1.0 if scale <= 1.5 else scale
    if scale <= 0:
        scale = 1.0
    return arr / scale


def _projection_quantile_metric(
    pixels: np.ndarray,
    projection_mode: str = "norm",
    eps: float = 1e-12,
) -> float:
    if pixels.shape[0] == 0:
        return 0.0

    data = pixels.astype(np.float64, copy=False)
    if projection_mode == "norm":
        denom = data.sum(axis=1, keepdims=True)
        safe = np.where(np.abs(denom) > eps, denom, 1.0)
        proj_data = data / safe
        proj_data[np.abs(denom[:, 0]) <= eps] = 0.0
    elif projection_mode == "raw":
        proj_data = data
    else:
        raise ValueError(f"Unsupported projection_mode: {projection_mode}")

    mean_vec = proj_data.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0

    projections = proj_data @ mean_vec / mean_norm
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


def _patch_selected_coord(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if pixels.shape[0] == 0:
        return np.zeros((2,), dtype=np.float64)

    data = pixels.astype(np.float64, copy=False)
    denom = data.sum(axis=1, keepdims=True)
    safe = np.where(np.abs(denom) > eps, denom, 1.0)

    feat = np.empty((data.shape[0], 2), dtype=np.float64)
    feat[:, 0] = data[:, 0] / safe[:, 0]
    feat[:, 1] = data[:, 2] / safe[:, 0]
    feat[np.abs(denom[:, 0]) <= eps] = 0.0
    return feat.mean(axis=0)


def _extract_patch_features(
    cube_3ch: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    projection_mode: str,
) -> List[PatchFeature]:
    h, w = cube_3ch.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)

    feats: List[PatchFeature] = []
    patch_id = 0
    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = cube_3ch[y0i:y1, x0i:x1, :]
            pixels = patch.reshape(-1, 3)
            feats.append(
                PatchFeature(
                    patch_id=patch_id,
                    bbox=(x0i, y0i, x1, y1),
                    q_ratio=_projection_quantile_metric(pixels, projection_mode=projection_mode),
                    coord=_patch_selected_coord(pixels),
                )
            )
            patch_id += 1
    return feats


def _dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    n = points.shape[0]
    if n == 0:
        return np.empty((0,), dtype=int)

    dmat = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    neighbors = [np.where(dmat[i] <= eps)[0].tolist() for i in range(n)]
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    is_core = np.array([len(neighbors[i]) >= min_samples for i in range(n)], dtype=bool)

    cluster_id = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if not is_core[i]:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        queue = list(neighbors[i])
        q_idx = 0
        while q_idx < len(queue):
            j = queue[q_idx]
            q_idx += 1
            if not visited[j]:
                visited[j] = True
                if is_core[j]:
                    queue.extend(neighbors[j])
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def _largest_cluster_indices(labels: np.ndarray) -> np.ndarray:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0,), dtype=int)
    largest_label = Counter(valid.tolist()).most_common(1)[0][0]
    return np.where(labels == largest_label)[0]


def _pixel_coverage_mask(
    image_shape: Sequence[int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_indices: Sequence[int],
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    pixel_mask = np.zeros((h, w), dtype=bool)
    for idx in selected_patch_indices:
        if idx < 0 or idx >= len(patch_bboxes):
            continue
        x0, y0, x1, y1 = patch_bboxes[int(idx)]
        pixel_mask[y0:y1, x0:x1] = True
    return pixel_mask


def _safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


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


def _rasterize_patch_values(
    image_shape: Sequence[int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    values: np.ndarray,
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    acc = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.float64)
    for idx, bbox in enumerate(patch_bboxes):
        x0, y0, x1, y1 = bbox
        v = float(values[idx]) if idx < len(values) else 0.0
        acc[y0:y1, x0:x1] += v
        cnt[y0:y1, x0:x1] += 1.0
    out = np.zeros((h, w), dtype=np.float64)
    valid = cnt > 0
    out[valid] = acc[valid] / cnt[valid]
    return out


def _draw_overlay_on_ax(ax, disp_img: np.ndarray, pixel_mask: np.ndarray, title: str) -> None:
    ax.imshow(disp_img)
    if pixel_mask.any():
        overlay = np.zeros((disp_img.shape[0], disp_img.shape[1], 4), dtype=np.float32)
        overlay[pixel_mask, 0] = 1.0
        overlay[pixel_mask, 3] = 0.30
        ax.imshow(overlay)
    ax.set_title(title)
    ax.set_axis_off()


def _draw_patch_grid_on_ax(
    ax,
    img: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    title: str,
) -> None:
    ax.imshow(img)
    h, w = img.shape[:2]
    y_edges = sorted({0, h} | {int(b[1]) for b in patch_bboxes} | {int(b[3]) for b in patch_bboxes})
    x_edges = sorted({0, w} | {int(b[0]) for b in patch_bboxes} | {int(b[2]) for b in patch_bboxes})
    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.5, alpha=0.9)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.5, alpha=0.9)
    for patch_id, bbox in enumerate(patch_bboxes):
        x0, y0, _, _ = bbox
        ax.text(
            x0 + 1.5,
            y0 + 4.5,
            str(patch_id),
            color="#f8f9fa",
            fontsize=5.5,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.58), "edgecolor": "none", "pad": 0.35},
        )
    ax.set_title(title)
    ax.set_axis_off()


def _draw_scatter_on_ax(
    ax,
    all_points: np.ndarray,
    threshold_points: np.ndarray,
    largest_cluster_local_idx: Sequence[int],
    channel_combo: str,
) -> None:
    if all_points.size > 0:
        ax.scatter(all_points[:, 0], all_points[:, 1], s=12, c="#d9d9d9", linewidths=0.0, alpha=0.55, label="all patches")
    if threshold_points.size > 0:
        ax.scatter(
            threshold_points[:, 0],
            threshold_points[:, 1],
            s=18,
            c="#457b9d",
            linewidths=0.0,
            alpha=0.85,
            label="stage1 selected",
        )
    if largest_cluster_local_idx:
        keep_idx = np.asarray(largest_cluster_local_idx, dtype=int)
        kept = threshold_points[keep_idx]
        ax.scatter(
            kept[:, 0],
            kept[:, 1],
            s=26,
            c="#c1121f",
            linewidths=0.0,
            alpha=0.95,
            label="largest DBSCAN cluster",
        )
    ax.set_xlabel(f"ch{channel_combo[0]} / sum(ch)")
    ax.set_ylabel(f"ch{channel_combo[2]} / sum(ch)")
    ax.set_title("Stage2 feature scatter")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
    ax.legend(loc="best", fontsize=8)


def _sorted_patch_boundary_rank(
    patch_feats: Sequence[PatchFeature],
    metric_threshold: float,
) -> int:
    sorted_feats = sorted(patch_feats, key=lambda feat: (float(feat.q_ratio), int(feat.patch_id)))
    return int(sum(1 for feat in sorted_feats if float(feat.q_ratio) < metric_threshold))


def _build_sorted_patch_montage(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeature],
) -> Tuple[np.ndarray, List[Dict[str, float]], Dict[str, int]]:
    if not patch_feats:
        return np.zeros((1, 1, 3), dtype=np.float32), [], {"tile_h": 1, "tile_w": 1, "n_cols": 1, "n_rows": 1}

    sorted_feats = sorted(patch_feats, key=lambda feat: (float(feat.q_ratio), int(feat.patch_id)))
    tile_h = max(int(feat.bbox[3] - feat.bbox[1]) for feat in sorted_feats)
    tile_w = max(int(feat.bbox[2] - feat.bbox[0]) for feat in sorted_feats)
    n_items = len(sorted_feats)
    n_cols = int(np.ceil(np.sqrt(n_items)))
    n_rows = int(np.ceil(n_items / max(n_cols, 1)))
    montage = np.ones((n_rows * tile_h, n_cols * tile_w, 3), dtype=np.float32)
    labels: List[Dict[str, float]] = []

    for rank, feat in enumerate(sorted_feats):
        row = rank // n_cols
        col = rank % n_cols
        x0, y0, x1, y1 = feat.bbox
        patch = img[y0:y1, x0:x1, :3]
        ph, pw = patch.shape[:2]
        top = row * tile_h
        left = col * tile_w
        montage[top:top + ph, left:left + pw] = patch
        labels.append(
            {
                "patch_id": float(feat.patch_id),
                "rank": float(rank),
                "x": float(left),
                "y": float(top),
                "w": float(pw),
                "h": float(ph),
                "q_ratio": float(feat.q_ratio),
            }
        )
    layout = {"tile_h": int(tile_h), "tile_w": int(tile_w), "n_cols": int(n_cols), "n_rows": int(n_rows)}
    return montage, labels, layout


def _draw_sorted_patch_montage_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence[PatchFeature],
    metric_threshold: float,
    title: str,
) -> None:
    montage, labels, layout = _build_sorted_patch_montage(img=img, patch_feats=patch_feats)
    ax.imshow(montage)
    for item in labels:
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["w"])
        h = float(item["h"])
        ax.plot([x, x + w, x + w, x, x], [y, y, y + h, y + h, y], color="#d9d9d9", linewidth=0.45, alpha=0.9)
        ax.text(
            x + 1.2,
            y + 4.0,
            f"{int(item['rank'])}:{int(item['patch_id'])}",
            color="#f8f9fa",
            fontsize=5.0,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.55), "edgecolor": "none", "pad": 0.35},
        )
    boundary_rank = _sorted_patch_boundary_rank(patch_feats, metric_threshold=metric_threshold)
    if 0 < boundary_rank < len(labels):
        first_mix = labels[boundary_rank]
        line_x = float(first_mix["x"])
        line_y0 = float(first_mix["y"])
        line_y1 = line_y0 + float(layout["tile_h"])
        ax.plot([line_x, line_x], [line_y0, line_y1], color="#c1121f", linewidth=3.0, linestyle="--", alpha=0.95)
        ax.text(
            line_x + 2.0,
            max(2.0, line_y0 - 3.0),
            f"threshold={metric_threshold:.2f} -> mix starts",
            color="#c1121f",
            fontsize=7.0,
            ha="left",
            va="bottom",
            bbox={"facecolor": (1.0, 1.0, 1.0, 0.86), "edgecolor": "#c1121f", "pad": 0.35},
        )
    ax.set_title(title)
    ax.set_axis_off()


def _selected_patch_features(
    patch_feats: Sequence[PatchFeature],
    selected_patch_ids: Sequence[int],
) -> List[PatchFeature]:
    keep = {int(idx) for idx in selected_patch_ids}
    return [feat for feat in patch_feats if int(feat.patch_id) in keep]


def _draw_patch_subset_montage_on_ax(
    ax,
    img: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_ids: Sequence[int],
    title: str,
) -> None:
    subset_feats = [
        PatchFeature(
            patch_id=int(idx),
            bbox=patch_bboxes[int(idx)],
            q_ratio=float(rank),
            coord=np.zeros((2,), dtype=np.float64),
        )
        for rank, idx in enumerate(sorted({int(v) for v in selected_patch_ids}))
        if 0 <= int(idx) < len(patch_bboxes)
    ]
    montage, labels, _ = _build_sorted_patch_montage(img=img, patch_feats=subset_feats)
    ax.imshow(montage)
    for item in labels:
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["w"])
        h = float(item["h"])
        ax.plot([x, x + w, x + w, x, x], [y, y, y + h, y + h, y], color="#d9d9d9", linewidth=0.45, alpha=0.9)
        ax.text(
            x + 1.2,
            y + 4.0,
            f"{int(item['patch_id'])}",
            color="#f8f9fa",
            fontsize=5.0,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.55), "edgecolor": "none", "pad": 0.35},
        )
    ax.set_title(title)
    ax.set_axis_off()


def _save_multi_combo_case_visual(
    display_img: np.ndarray,
    image_name: str,
    label: str,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    combo_cases: Sequence[Dict[str, object]],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panel_count = 2 + len(combo_cases) + 1
    n_cols = 2
    n_rows = int(np.ceil(panel_count / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.0, 5.6 * n_rows), dpi=180)
    flat_axes = np.atleast_1d(axes).ravel()

    _draw_patch_grid_on_ax(flat_axes[0], img=display_img, patch_bboxes=patch_bboxes, title="Reference JPG + patch grid")

    selected_sets = []
    for ax, combo_case in zip(flat_axes[1:], combo_cases):
        row = combo_case["row"]
        patch_feats = combo_case["patch_feats"]
        combo_token = str(combo_case["combo_token"])
        stage1_patch_feats = _selected_patch_features(patch_feats, row["threshold_patch_ids"])
        _draw_sorted_patch_montage_on_ax(
            ax,
            img=display_img,
            patch_feats=patch_feats,
            metric_threshold=float(row["metric_threshold"]),
            title=(
                f"combo {combo_token} | threshold={float(row['metric_threshold']):.4f}\n"
                f"sorted by q-ratio, pure count={len(stage1_patch_feats)}"
            ),
        )
        selected_sets.append({int(v) for v in row["threshold_patch_ids"]})

    intersection_ids = sorted(set.intersection(*selected_sets)) if selected_sets else []
    intersection_mask = _pixel_coverage_mask(
        image_shape=display_img.shape[:2],
        patch_bboxes=patch_bboxes,
        selected_patch_indices=intersection_ids,
    )
    _draw_overlay_on_ax(
        flat_axes[len(combo_cases) + 1],
        disp_img=display_img,
        pixel_mask=intersection_mask,
        title=f"Intersection highlighted on image (count={len(intersection_ids)})",
    )
    intersection_ax = flat_axes[len(combo_cases) + 2]
    _draw_patch_subset_montage_on_ax(
        intersection_ax,
        img=display_img,
        patch_bboxes=patch_bboxes,
        selected_patch_ids=intersection_ids,
        title=f"Pure patch intersection across combos (count={len(intersection_ids)})",
    )

    for ax in flat_axes[panel_count:]:
        ax.set_axis_off()

    combo_desc = ", ".join(
        f"{str(case['combo_token'])}:{float(case['row']['metric_threshold']):.4f}" for case in combo_cases
    )
    fig.suptitle(
        f"Stage1 multi-combo visualization | image={image_name} | label={label} | thresholds={combo_desc}",
        fontsize=12,
        y=0.995,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _parse_channel_combo(raw: str) -> Tuple[int, int, int]:
    token = str(raw).strip().replace(",", "").replace("-", "").replace("_", "")
    if len(token) != 3 or any(ch < "1" or ch > "9" for ch in token):
        raise ValueError(f"Invalid channel combo: {raw}. Use forms like 147 or 1,4,7")
    values = tuple(int(ch) for ch in token)
    if len(set(values)) != 3:
        raise ValueError(f"Channel combo must contain 3 distinct channels: {raw}")
    return values


def _combo_token(combo: Tuple[int, int, int]) -> str:
    return "".join(str(v) for v in combo)


def _parse_combo_metric_thresholds(
    raw_items: Optional[Sequence[str]],
    combos: Sequence[Tuple[int, int, int]],
    default_threshold: float,
    saved_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    threshold_map = {_combo_token(combo): float(default_threshold) for combo in combos}
    if saved_thresholds:
        for combo_token, threshold in saved_thresholds.items():
            if combo_token in threshold_map:
                threshold_map[combo_token] = float(threshold)
    if not raw_items:
        return threshold_map

    valid_tokens = set(threshold_map.keys())
    for raw in raw_items:
        token = str(raw).strip()
        if ":" not in token:
            raise ValueError(
                f"Invalid combo threshold spec: {raw}. Use forms like 123:1.5 or 4,5,6:1.2"
            )
        combo_raw, threshold_raw = token.split(":", 1)
        combo_token = _combo_token(_parse_channel_combo(combo_raw))
        if combo_token not in valid_tokens:
            raise ValueError(
                f"Combo threshold provided for {combo_token}, but it is not present in --channel_combos"
            )
        try:
            threshold = float(threshold_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid threshold value in spec: {raw}") from exc
        threshold_map[combo_token] = threshold
    return threshold_map


def _confusion_counts(rows: Sequence[Dict[str, object]], pred_key: str) -> Dict[str, int]:
    tp = sum(1 for row in rows if row["label"] == "mix" and row[pred_key] == "mix")
    tn = sum(1 for row in rows if row["label"] == "pure" and row[pred_key] == "pure")
    fp = sum(1 for row in rows if row["label"] == "pure" and row[pred_key] == "mix")
    fn = sum(1 for row in rows if row["label"] == "mix" and row[pred_key] == "pure")
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _summary(rows: Sequence[Dict[str, object]], pred_key: str) -> Dict[str, object]:
    total = len(rows)
    pure_total = sum(1 for row in rows if row["label"] == "pure")
    mix_total = sum(1 for row in rows if row["label"] == "mix")
    pure_correct = sum(1 for row in rows if row["label"] == "pure" and row[pred_key] == "pure")
    mix_correct = sum(1 for row in rows if row["label"] == "mix" and row[pred_key] == "mix")
    confusion = _confusion_counts(rows, pred_key=pred_key)

    mix_precision = _safe_div(confusion["tp"], confusion["tp"] + confusion["fp"])
    mix_recall = _safe_div(confusion["tp"], confusion["tp"] + confusion["fn"])
    mix_f1 = _safe_div(2.0 * mix_precision * mix_recall, mix_precision + mix_recall)

    return {
        "total_images": int(total),
        "accuracy_all": _safe_div(pure_correct + mix_correct, total),
        "accuracy_pure": _safe_div(pure_correct, pure_total),
        "accuracy_mix": _safe_div(mix_correct, mix_total),
        "mix_precision": mix_precision,
        "mix_recall": mix_recall,
        "mix_f1": mix_f1,
        "confusion_matrix": {
            "labels": ["pure", "mix"],
            "rows_gt_cols_pred": [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]],
        },
    }


def _evaluate_feature(
    points: np.ndarray,
    q_ratios: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    image_shape: Sequence[int],
    metric_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    image_pure_area_threshold: float,
) -> Dict[str, object]:
    threshold_idx = np.where(q_ratios < metric_threshold)[0]
    threshold_points = points[threshold_idx] if threshold_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
    cluster_labels = _dbscan_labels(threshold_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_cluster_local_idx = _largest_cluster_indices(cluster_labels)
    clustered_patch_idx = (
        threshold_idx[largest_cluster_local_idx] if largest_cluster_local_idx.size > 0 else np.empty((0,), dtype=int)
    )

    pure_pixel_mask = _pixel_coverage_mask(
        image_shape=image_shape,
        patch_bboxes=patch_bboxes,
        selected_patch_indices=clustered_patch_idx.tolist(),
    )

    total_patch_count = int(q_ratios.size)
    threshold_patch_count = int(threshold_idx.size)
    clustered_patch_count = int(clustered_patch_idx.size)
    pure_area = float(np.sum(pure_pixel_mask))
    total_area = float(int(image_shape[0]) * int(image_shape[1]))
    pure_area_ratio = _safe_div(pure_area, total_area)

    return {
        "pred_label": "pure" if pure_area_ratio > image_pure_area_threshold else "mix",
        "pure_area_ratio": pure_area_ratio,
        "pure_patch_ratio": _safe_div(threshold_patch_count, total_patch_count),
        "clustered_patch_ratio": _safe_div(clustered_patch_count, total_patch_count),
        "threshold_patch_count": threshold_patch_count,
        "clustered_patch_count": clustered_patch_count,
        "total_patch_count": total_patch_count,
        "threshold_patch_ids": threshold_idx.tolist(),
        "clustered_patch_ids": clustered_patch_idx.tolist(),
        "threshold_points": threshold_points,
        "largest_cluster_local_idx": largest_cluster_local_idx.tolist(),
        "pure_pixel_mask": pure_pixel_mask,
    }


def _analyze_single_image(
    array_path: Path,
    gt_label: str,
    cube: np.ndarray,
    cube_norm: np.ndarray,
    base_display_img: Optional[np.ndarray],
    jpg_dir: Path,
    combo: Tuple[int, int, int],
    projection_mode: str,
    metric_threshold: float,
    image_pure_area_threshold: float,
    dbscan_eps: float,
    dbscan_min_samples: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Dict[str, object]:
    combo_idx = [ch - 1 for ch in combo]
    cube_3ch = cube_norm[..., combo_idx]

    patch_feats = _extract_patch_features(
        cube_3ch=cube_3ch,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        projection_mode=projection_mode,
    )
    q_ratios = np.asarray([feat.q_ratio for feat in patch_feats], dtype=np.float64)
    points = np.asarray([feat.coord for feat in patch_feats], dtype=np.float64)
    patch_bboxes = [feat.bbox for feat in patch_feats]

    feature_result = _evaluate_feature(
        points=points,
        q_ratios=q_ratios,
        patch_bboxes=patch_bboxes,
        image_shape=cube.shape[:2],
        metric_threshold=metric_threshold,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        image_pure_area_threshold=image_pure_area_threshold,
    )

    stage1_pred = "pure" if feature_result["pure_patch_ratio"] > image_pure_area_threshold else "mix"
    stage2_pred = str(feature_result["pred_label"])
    combo_token = _combo_token(combo)

    display_img = base_display_img
    if display_img is None:
        display_img = _normalize_for_display(cube_3ch[..., :3])

    row = {
        "image_name": array_path.name,
        "image_path": str(array_path),
        "label": gt_label,
        "channel_combo": combo_token,
        "projection_mode": projection_mode,
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "dbscan_eps": float(dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "pred_label_stage1": stage1_pred,
        "pred_label_stage2": stage2_pred,
        "is_correct_stage2": int(stage2_pred == gt_label),
        "total_patch_count": int(feature_result["total_patch_count"]),
        "threshold_patch_count": int(feature_result["threshold_patch_count"]),
        "clustered_patch_count": int(feature_result["clustered_patch_count"]),
        "pure_patch_ratio": float(feature_result["pure_patch_ratio"]),
        "clustered_patch_ratio": float(feature_result["clustered_patch_ratio"]),
        "pure_area_ratio": float(feature_result["pure_area_ratio"]),
        "q_ratio_mean": float(q_ratios.mean()) if q_ratios.size > 0 else 0.0,
        "q_ratio_median": float(np.median(q_ratios)) if q_ratios.size > 0 else 0.0,
        "q_ratio_min": float(q_ratios.min()) if q_ratios.size > 0 else 0.0,
        "q_ratio_max": float(q_ratios.max()) if q_ratios.size > 0 else 0.0,
        "threshold_patch_ids": feature_result["threshold_patch_ids"],
        "clustered_patch_ids": feature_result["clustered_patch_ids"],
    }

    return {
        "row": row,
        "patch_feats": patch_feats,
        "patch_bboxes": patch_bboxes,
        "display_img": display_img,
        "combo_token": combo_token,
    }


def _process_image_task(task: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    array_path = Path(str(task["array_path"]))
    gt_label = str(task["gt_label"])
    jpg_dir = Path(str(task["jpg_dir"]))
    combos = [tuple(int(v) for v in combo) for combo in task["combos"]]
    combo_metric_thresholds = {str(k): float(v) for k, v in dict(task["combo_metric_thresholds"]).items()}
    projection_mode = str(task["projection_mode"])
    image_pure_area_threshold = float(task["image_pure_area_threshold"])
    dbscan_eps = float(task["dbscan_eps"])
    dbscan_min_samples = int(task["dbscan_min_samples"])
    win_h = int(task["win_h"])
    win_w = int(task["win_w"])
    stride_h = int(task["stride_h"])
    stride_w = int(task["stride_w"])
    multi_case_dir = Path(str(task["multi_case_dir"]))

    cube = np.load(array_path)
    if cube.ndim != 3 or cube.shape[-1] != 9:
        raise ValueError(f"Expected MSI cube with shape [H, W, 9], got {cube.shape} from {array_path}")
    cube_norm = _normalize_cube(cube)
    base_display_img = _load_display_image(array_path, jpg_dir, cube.shape[:2])

    combo_cases = []
    ref_patch_bboxes = None
    ref_display_img = None
    rows_by_combo: Dict[str, Dict[str, object]] = {}
    for combo in combos:
        combo_token = _combo_token(combo)
        combo_metric_threshold = combo_metric_thresholds[combo_token]
        case = _analyze_single_image(
            array_path=array_path,
            gt_label=gt_label,
            cube=cube,
            cube_norm=cube_norm,
            base_display_img=base_display_img,
            jpg_dir=jpg_dir,
            combo=combo,
            projection_mode=projection_mode,
            metric_threshold=combo_metric_threshold,
            image_pure_area_threshold=image_pure_area_threshold,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        rows_by_combo[combo_token] = case["row"]
        combo_cases.append(case)
        if ref_patch_bboxes is None:
            ref_patch_bboxes = case["patch_bboxes"]
            ref_display_img = case["display_img"]
        elif ref_patch_bboxes != case["patch_bboxes"]:
            raise RuntimeError(f"Patch grid mismatch across combos for {array_path}")

    if ref_patch_bboxes is None or ref_display_img is None:
        raise RuntimeError(f"Failed to analyze image for combo comparison: {array_path}")

    _save_multi_combo_case_visual(
        display_img=ref_display_img,
        image_name=array_path.name,
        label=gt_label,
        patch_bboxes=ref_patch_bboxes,
        combo_cases=combo_cases,
        out_path=multi_case_dir / f"{array_path.stem}.png",
    )
    return rows_by_combo


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Stage1 Q-ratio + Stage2 DBSCAN analysis for 9-channel MSI by selecting any 3 channels. "
            "Example combos: 147 258 369"
        )
    )
    parser.add_argument("--input", type=Path, nargs="+", default=[DEFAULT_INPUT], help="One or more MSI .npy directories or files.")
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR, help="Directory containing reference JPGs.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT, help="Output root for PNG/CSV/JSON results.")
    parser.add_argument("--channel_combos", nargs="+", default=list(DEFAULT_CHANNEL_COMBOS), help="3-channel combos such as 147 258 369 or 1,4,7.")
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--metric_threshold", type=float, default=1.5)
    parser.add_argument(
        "--projection_mode",
        choices=("norm", "raw"),
        default="norm",
        help="Projection mode for q-ratio. 'norm' normalizes each pixel by channel sum before projection; 'raw' projects original RGB/channel values.",
    )
    parser.add_argument(
        "--combo_metric_thresholds",
        nargs="+",
        default=None,
        help="Optional per-combo stage1 thresholds such as 123:1.5 456:1.2. Unspecified combos fall back to --metric_threshold.",
    )
    parser.add_argument(
        "--use_saved_thresholds",
        action="store_true",
        help="Use the built-in saved combo threshold preset for matching channel combos before applying any explicit --combo_metric_thresholds overrides.",
    )
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--dbscan_eps", type=float, default=0.0045)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260429)
    parser.add_argument("--workers", type=int, default=max(os.cpu_count() or 1, 1), help="Number of worker processes. Default uses all CPU cores.")
    parser.add_argument("--exclude_bright_report", type=Path, default=DEFAULT_BRIGHT_REPORT, help="Report file listing all-bright MSI files to exclude from sampling.")
    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
    if args.dbscan_min_samples <= 0:
        raise ValueError("--dbscan_min_samples must be > 0")
    if args.max_images < 0 or args.random_sample < 0:
        raise ValueError("--max_images and --random_sample must be >= 0")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")

    combos = [_parse_channel_combo(raw) for raw in args.channel_combos]
    combo_metric_thresholds = _parse_combo_metric_thresholds(
        raw_items=args.combo_metric_thresholds,
        combos=combos,
        default_threshold=args.metric_threshold,
        saved_thresholds=DEFAULT_SAVED_COMBO_THRESHOLDS if args.use_saved_thresholds else None,
    )
    excluded_filenames = _parse_bright_file_exclusions(args.exclude_bright_report)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_infos = []
    for input_path in args.input:
        array_paths = _collect_arrays(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
            excluded_filenames=excluded_filenames,
        )
        if not array_paths:
            raise RuntimeError(f"No .npy arrays found under {input_path}")

        source_name = input_path.stem if input_path.is_dir() else input_path.parent.stem
        labels_csv = input_path / "labels.csv" if input_path.is_dir() else input_path.parent / "labels.csv"
        label_map = _load_label_map(labels_csv if labels_csv.exists() else None, array_paths)
        missing_labels = [p.name for p in array_paths if p.name not in label_map]
        if missing_labels:
            raise RuntimeError(f"Missing labels for {len(missing_labels)} arrays under {input_path}. Examples: {missing_labels[:10]}")
        source_infos.append({"source_name": source_name, "array_paths": array_paths, "label_map": label_map})

    combo_rows_map: Dict[str, List[Dict[str, object]]] = {_combo_token(combo): [] for combo in combos}

    image_tasks: List[Dict[str, object]] = []
    total_images = 0
    for source_info in source_infos:
        source_name = str(source_info["source_name"])
        array_paths = list(source_info["array_paths"])
        label_map = dict(source_info["label_map"])
        total_images += len(array_paths)
        for array_path in array_paths:
            image_tasks.append(
                {
                    "source_name": source_name,
                    "array_path": str(array_path),
                    "gt_label": label_map[array_path.name],
                    "jpg_dir": str(args.jpg_dir),
                    "combos": [list(combo) for combo in combos],
                    "combo_metric_thresholds": combo_metric_thresholds,
                    "projection_mode": args.projection_mode,
                    "image_pure_area_threshold": args.image_pure_area_threshold,
                    "dbscan_eps": args.dbscan_eps,
                    "dbscan_min_samples": args.dbscan_min_samples,
                    "win_h": args.win_h,
                    "win_w": args.win_w,
                    "stride_h": args.stride_h,
                    "stride_w": args.stride_w,
                    "multi_case_dir": str(args.output_dir / "multi-combo-cases"),
                }
            )

    processed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_process_image_task, task) for task in image_tasks]
        for future in as_completed(futures):
            rows_by_combo = future.result()
            for combo_token, row in rows_by_combo.items():
                combo_rows_map[combo_token].append(row)
            processed += 1
            if processed % 10 == 0 or processed == total_images:
                print(f"multi-combo: processed {processed}/{total_images}")

    for combo in combos:
        combo_token = _combo_token(combo)
        combo_rows = combo_rows_map[combo_token]
        combo_dir = args.output_dir / f"combo-{combo_token}"
        summary_json = combo_dir / "summary.json"
        summary_csv = combo_dir / "summary.csv"
        metrics_json = combo_dir / "metrics.json"

        combo_dir.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(combo_rows, ensure_ascii=False, indent=2), encoding="utf-8")

        csv_keys = [
            "image_name",
            "image_path",
            "label",
            "channel_combo",
            "pred_label_stage1",
            "pred_label_stage2",
            "is_correct_stage2",
            "metric_threshold",
            "image_pure_area_threshold",
            "dbscan_eps",
            "dbscan_min_samples",
            "win_h",
            "win_w",
            "stride_h",
            "stride_w",
            "total_patch_count",
            "threshold_patch_count",
            "clustered_patch_count",
            "pure_patch_ratio",
            "clustered_patch_ratio",
            "pure_area_ratio",
            "q_ratio_mean",
            "q_ratio_median",
            "q_ratio_min",
            "q_ratio_max",
        ]
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_keys)
            writer.writeheader()
            for row in combo_rows:
                writer.writerow({key: row[key] for key in csv_keys})

        metrics_payload = {
            "channel_combo": combo_token,
            "stage1_summary": _summary(combo_rows, pred_key="pred_label_stage1"),
            "stage2_summary": _summary(combo_rows, pred_key="pred_label_stage2"),
        }
        metrics_json.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Done] combo {combo_token} exported to {combo_dir}")


if __name__ == "__main__":
    main()
