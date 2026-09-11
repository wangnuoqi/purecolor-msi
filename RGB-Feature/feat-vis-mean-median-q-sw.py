#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from html import escape
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from feat_extract_v4 import (
    IMG_SUFFIXES,
    _collect_images,
    _global_mid_brightness_mask,
    _read_image_lossless,
)


@dataclass
class PatchFeatureVis:
    patch_id: int
    grid_row: int
    grid_col: int
    bbox: Tuple[int, int, int, int]
    area: int
    valid_area: int
    mean_feat: np.ndarray
    median_feat: np.ndarray
    distance: float
    chrom_q: float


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


def _infer_label_from_path(path: Path) -> Optional[str]:
    low_parts = [part.lower() for part in path.parts]
    for part in reversed(low_parts[-4:]):
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", part) if tok]
        if any(tok == "pure" or tok.startswith("pure") for tok in tokens):
            return "pure"
        if any(tok == "mix" or tok.startswith("mix") for tok in tokens):
            return "mix"

    stem = path.stem.lower()
    if stem.startswith("pure_"):
        return "pure"
    if stem.startswith("mix_"):
        return "mix"
    return None


def _load_label_map(labels_csv: Optional[Path], image_paths: Sequence[Path]) -> Dict[str, str]:
    label_map: Dict[str, str] = {}
    name_set = {p.name for p in image_paths}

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

    for path in image_paths:
        if path.name in label_map:
            continue
        inferred = _infer_label_from_path(path)
        if inferred is not None:
            label_map[path.name] = inferred

    return label_map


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
    gamma_exponent = 1.0 / gamma if gamma > 0 else 1.0
    return np.power(normalized, gamma_exponent)


def _sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)

    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def _feature_axis_labels(feature_mode: str) -> Tuple[str, str]:
    if feature_mode == "rgb_ratio":
        return ("R / (R + G + B)", "G / (R + G + B)")
    if feature_mode == "rg_bg":
        return ("R / G", "B / G")
    raise ValueError(f"Unsupported feature_mode: {feature_mode}")


def _pixels_to_feature(pixels_rgb: np.ndarray, feature_mode: str, eps: float = 1e-6) -> np.ndarray:
    if pixels_rgb.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    pixels = pixels_rgb.astype(np.float64, copy=False)
    if feature_mode == "rgb_ratio":
        denom = pixels.sum(axis=1, keepdims=True)
        safe = np.where(denom > 0.0, denom, 1.0)
        feat = np.empty((pixels.shape[0], 2), dtype=np.float64)
        feat[:, 0] = pixels[:, 0] / safe[:, 0]
        feat[:, 1] = pixels[:, 1] / safe[:, 0]
        feat[denom[:, 0] <= 0.0] = 0.0
        return feat

    if feature_mode == "rg_bg":
        g = pixels[:, 1]
        safe_g = np.where(np.abs(g) > eps, g, eps)
        feat = np.empty((pixels.shape[0], 2), dtype=np.float64)
        feat[:, 0] = pixels[:, 0] / safe_g
        feat[:, 1] = pixels[:, 2] / safe_g
        return feat

    raise ValueError(f"Unsupported feature_mode: {feature_mode}")


def _select_patch_pixels(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float,
    min_valid_pixels: int,
    ) -> Tuple[np.ndarray, int]:
    pixels = patch.reshape(-1, 3)
    mask_flat = patch_mask.reshape(-1)

    valid_count = int(mask_flat.sum())
    total_count = int(mask_flat.size)
    min_need = max(min_valid_pixels, int(total_count * min_valid_ratio))

    if valid_count >= min_need:
        pixels = pixels[mask_flat]

    return pixels, valid_count


def _pixels_to_rg_bg_space(
    pixels_rgb: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    if pixels_rgb.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    pixels = pixels_rgb.astype(np.float64, copy=False)
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]
    safe_g = np.where(np.abs(g) > eps, g, eps)
    x = r / safe_g
    y = b / safe_g
    return np.stack([x, y], axis=1)


def _rgb_projection_quantile_metric(pixels_rgb: np.ndarray, eps: float = 1e-12) -> float:
    if pixels_rgb.shape[0] == 0:
        return 0.0
    pixels = pixels_rgb.astype(np.float64, copy=False)
    mean_vec = pixels.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0

    # Project every RGB vector onto the mean-RGB direction and compare tail to inner quantile.
    projections = pixels @ mean_vec / mean_norm
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


def _compute_patch_feature(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float,
    min_valid_pixels: int,
    feature_mode: str,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    pixels, valid_count = _select_patch_pixels(
        patch=patch,
        patch_mask=patch_mask,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
    )

    feat = _pixels_to_feature(pixels, feature_mode=feature_mode)
    if feat.shape[0] == 0:
        zero = np.array([0.0, 0.0], dtype=np.float64)
        return zero, zero, valid_count, 0.0

    chrom_q = _rgb_projection_quantile_metric(pixels)
    return feat.mean(axis=0), np.median(feat, axis=0), valid_count, chrom_q


def extract_patch_features_for_vis(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    feature_mode: str,
) -> List[PatchFeatureVis]:
    h, w = img.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)
    n_rows = int(ys.size)
    n_cols = int(xs.size)

    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    feats: List[PatchFeatureVis] = []
    patch_id = 0
    for gy in range(n_rows):
        for gx in range(n_cols):
            y0 = int(ys[gy])
            x0 = int(xs[gx])
            y1 = min(y0 + win_h, h)
            x1 = min(x0 + win_w, w)

            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            mean_feat, median_feat, valid_area, chrom_q = _compute_patch_feature(
                patch=patch,
                patch_mask=patch_mask,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
                feature_mode=feature_mode,
            )
            distance = float(np.linalg.norm(mean_feat - median_feat))

            feats.append(
                PatchFeatureVis(
                    patch_id=patch_id,
                    grid_row=gy,
                    grid_col=gx,
                    bbox=(x0, y0, x1, y1),
                    area=int((y1 - y0) * (x1 - x0)),
                    valid_area=int(valid_area),
                    mean_feat=mean_feat,
                    median_feat=median_feat,
                    distance=distance,
                    chrom_q=chrom_q,
                )
            )
            patch_id += 1

    return feats


def _draw_patch_grid_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    title: str,
    selected_patch_ids: Optional[Sequence[int]] = None,
) -> None:
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    ax.imshow(img)

    y_edges = sorted({0, h} | {int(feat.bbox[1]) for feat in patch_feats} | {int(feat.bbox[3]) for feat in patch_feats})
    x_edges = sorted({0, w} | {int(feat.bbox[0]) for feat in patch_feats} | {int(feat.bbox[2]) for feat in patch_feats})

    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    selected_set = {int(x) for x in selected_patch_ids} if selected_patch_ids is not None else set()
    for feat in patch_feats:
        if feat.patch_id not in selected_set:
            continue
        x0, y0, x1, y1 = feat.bbox
        ax.add_patch(
            plt.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor=(0.76, 0.07, 0.12, 0.24),
                edgecolor=(0.76, 0.07, 0.12, 0.95),
                linewidth=1.4,
            )
        )

    for feat in patch_feats:
        x0, y0, x1, y1 = feat.bbox
        ax.text(
            x0 + 1.2,
            y0 + 4.0,
            str(feat.patch_id),
            color="#f8f9fa",
            fontsize=5.0,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.55), "edgecolor": "none", "pad": 0.35},
        )

    ax.set_title(title)
    ax.set_axis_off()


def _draw_mean_median_scatter_on_ax(
    ax,
    mean_points: np.ndarray,
    median_points: np.ndarray,
    distances: np.ndarray,
    feature_mode: str,
    title: str,
) -> None:
    x_label, y_label = _feature_axis_labels(feature_mode)

    if mean_points.size > 0:
        for idx in range(mean_points.shape[0]):
            ax.plot(
                [mean_points[idx, 0], median_points[idx, 0]],
                [mean_points[idx, 1], median_points[idx, 1]],
                color="#808080",
                linewidth=0.7,
                alpha=0.45,
                zorder=1,
            )

        ax.scatter(
            mean_points[:, 0],
            mean_points[:, 1],
            s=20,
            c="#c1121f",
            linewidths=0.0,
            alpha=0.92,
            label="mean",
            zorder=3,
        )
        ax.scatter(
            median_points[:, 0],
            median_points[:, 1],
            s=20,
            c="#1d3557",
            linewidths=0.0,
            alpha=0.92,
            label="median",
            zorder=4,
        )

        for idx in range(mean_points.shape[0]):
            ax.text(
                float(mean_points[idx, 0]),
                float(mean_points[idx, 1]),
                str(idx),
                fontsize=5.0,
                color="#8b0000",
                ha="left",
                va="bottom",
                zorder=5,
            )
            ax.text(
                float(median_points[idx, 0]),
                float(median_points[idx, 1]),
                str(idx),
                fontsize=5.0,
                color="#0b2545",
                ha="left",
                va="top",
                zorder=6,
            )

    all_points = np.vstack([mean_points, median_points]) if mean_points.size > 0 else np.zeros((0, 2), dtype=np.float64)
    if all_points.size > 0:
        mins = all_points.min(axis=0)
        maxs = all_points.max(axis=0)
        spans = np.maximum(maxs - mins, 1e-6)
        padding = np.maximum(0.08 * spans, 0.02)
        ax.set_xlim(float(mins[0] - padding[0]), float(maxs[0] + padding[0]))
        ax.set_ylim(float(mins[1] - padding[1]), float(maxs[1] + padding[1]))
    else:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

    mean_distance = float(distances.mean()) if distances.size > 0 else 0.0
    median_distance = float(np.median(distances)) if distances.size > 0 else 0.0
    max_distance = float(distances.max()) if distances.size > 0 else 0.0

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(
        f"{title}\n"
        f"pair distance mean={mean_distance:.6f}, median={median_distance:.6f}, max={max_distance:.6f}"
    )
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    ax.legend(loc="best")


def _save_summary_figure(
    disp_img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    mean_points: np.ndarray,
    median_points: np.ndarray,
    out_path: Path,
    title: str,
    feature_mode: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(19.5, 13.6), dpi=180)
    flat_axes = axes.ravel()

    _draw_patch_grid_on_ax(
        ax=flat_axes[0],
        img=disp_img,
        patch_feats=patch_feats,
        title="image patch grid with indices",
        selected_patch_ids=None,
    )
    _draw_mean_median_scatter_on_ax(
        ax=flat_axes[1],
        mean_points=mean_points,
        median_points=median_points,
        distances=np.asarray([feat.distance for feat in patch_feats], dtype=np.float64),
        feature_mode=feature_mode,
        title="mean vs median per patch",
    )
    _draw_quantile_metric_on_ax(
        ax=flat_axes[2],
        patch_feats=patch_feats,
        title="RGB projection quantile ratio per patch",
    )
    _draw_sorted_patch_montage_on_ax(
        ax=flat_axes[3],
        img=disp_img,
        patch_feats=patch_feats,
        title="patches reordered by metric ascending (rank:patch_id)",
    )

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _draw_quantile_metric_on_ax(
    ax,
    patch_feats: Sequence[PatchFeatureVis],
    title: str,
) -> None:
    patch_ids = np.asarray([feat.patch_id for feat in patch_feats], dtype=np.int64)
    q_metrics = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)

    if q_metrics.size > 0:
        ax.plot(
            patch_ids,
            q_metrics,
            color="#8b0000",
            linewidth=1.2,
            marker="o",
            markersize=3.0,
            alpha=0.92,
        )
        ax.bar(
            patch_ids,
            q_metrics,
            color="#f4a261",
            width=0.72,
            edgecolor="#ffffff",
            linewidth=0.4,
            alpha=0.88,
        )

    ax.set_xlabel("patch id")
    ax.set_ylabel("(Q90(proj) + eps) / (Q10(proj) + eps)")
    ax.set_title(
        f"{title}\n"
        f"mean={float(q_metrics.mean()) if q_metrics.size > 0 else 0.0:.6f}, "
        f"median={float(np.median(q_metrics)) if q_metrics.size > 0 else 0.0:.6f}, "
        f"max={float(q_metrics.max()) if q_metrics.size > 0 else 0.0:.6f}"
    )
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    if patch_ids.size > 0:
        ax.set_xticks(patch_ids)
        ax.tick_params(axis="x", labelsize=7)


def _build_sorted_patch_montage(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    if not patch_feats:
        return np.zeros((1, 1, 3), dtype=np.float32), []

    sorted_feats = sorted(patch_feats, key=lambda feat: (float(feat.chrom_q), int(feat.patch_id)))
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
                "metric": float(feat.chrom_q),
                "x": float(left),
                "y": float(top),
                "w": float(pw),
                "h": float(ph),
            }
        )

    return montage, labels


def _draw_sorted_patch_montage_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    title: str,
) -> None:
    montage, labels = _build_sorted_patch_montage(img=img, patch_feats=patch_feats)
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

    ax.set_title(title)
    ax.set_axis_off()


def _format_bbox_text(bbox: Sequence[int]) -> str:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    return f"(x0={x0}, y0={y0}, x1={x1}, y1={y1})"


def _patch_crop_to_data_uri(patch_rgb: np.ndarray) -> str:
    import base64
    import io

    try:
        import imageio.v3 as iio
    except Exception:  # pragma: no cover
        import imageio as iio

    buf = io.BytesIO()
    patch_arr = np.asarray(patch_rgb)
    if patch_arr.dtype.kind == "f":
        scale = 255.0 if float(patch_arr.max()) <= 1.0 else 1.0
        patch_u8 = np.clip(np.round(patch_arr * scale), 0, 255).astype(np.uint8, copy=False)
    else:
        patch_u8 = np.clip(patch_arr, 0, 255).astype(np.uint8, copy=False)
    iio.imwrite(buf, patch_u8, extension=".png")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_patch_hover_html(
    feat: PatchFeatureVis,
    patch_rgb: np.ndarray,
    point_kind: str,
) -> str:
    crop_uri = _patch_crop_to_data_uri(patch_rgb)
    return (
        f"<b>{escape(point_kind)}</b><br>"
        f"patch_id={feat.patch_id}<br>"
        f"grid=({feat.grid_row}, {feat.grid_col})<br>"
        f"bbox={escape(_format_bbox_text(feat.bbox))}<br>"
        f"valid_area={feat.valid_area}/{feat.area}<br>"
        f"distance={feat.distance:.6f}<br>"
        f"chrom_q={feat.chrom_q:.6f}<br>"
        f"<img src=\"{crop_uri}\" width=\"96\" height=\"96\">"
        "<extra></extra>"
    )


def _save_interactive_html_fallback(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    mean_points: np.ndarray,
    median_points: np.ndarray,
    out_path: Path,
    title: str,
    feature_mode: str,
) -> None:
    x_label, y_label = _feature_axis_labels(feature_mode)
    image_uri = _patch_crop_to_data_uri(img)
    img_h, img_w = img.shape[:2]
    q_metrics = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)
    sorted_montage, sorted_labels = _build_sorted_patch_montage(img=img, patch_feats=patch_feats)
    sorted_uri = _patch_crop_to_data_uri(sorted_montage)
    sorted_h, sorted_w = sorted_montage.shape[:2]

    all_points = np.vstack([mean_points, median_points]) if mean_points.size > 0 else np.zeros((0, 2), dtype=np.float64)
    if all_points.size > 0:
        mins = all_points.min(axis=0)
        maxs = all_points.max(axis=0)
        spans = np.maximum(maxs - mins, 1e-6)
        padding = np.maximum(0.08 * spans, 0.02)
        x_min = float(mins[0] - padding[0])
        x_max = float(maxs[0] + padding[0])
        y_min = float(mins[1] - padding[1])
        y_max = float(maxs[1] + padding[1])
    else:
        x_min, x_max = 0.0, 1.0
        y_min, y_max = 0.0, 1.0

    left_pad = 78.0
    right_pad = 24.0
    top_pad = 28.0
    bottom_pad = 64.0
    plot_w = 900.0
    plot_h = 760.0
    svg_w = left_pad + plot_w + right_pad
    svg_h = top_pad + plot_h + bottom_pad
    metric_svg_w = 920.0
    metric_svg_h = 340.0
    metric_left_pad = 64.0
    metric_right_pad = 22.0
    metric_top_pad = 26.0
    metric_bottom_pad = 52.0
    metric_plot_w = metric_svg_w - metric_left_pad - metric_right_pad
    metric_plot_h = metric_svg_h - metric_top_pad - metric_bottom_pad

    def map_x(xv: float) -> float:
        denom = max(x_max - x_min, 1e-12)
        return left_pad + (xv - x_min) / denom * plot_w

    def map_y(yv: float) -> float:
        denom = max(y_max - y_min, 1e-12)
        return top_pad + plot_h - (yv - y_min) / denom * plot_h

    def metric_bar_x(pid: int, total_count: int) -> float:
        if total_count <= 0:
            return metric_left_pad
        step = metric_plot_w / total_count
        return metric_left_pad + pid * step + 0.08 * step

    def metric_bar_w(total_count: int) -> float:
        if total_count <= 0:
            return 0.0
        step = metric_plot_w / total_count
        return max(1.0, 0.84 * step)

    def metric_bar_h(value: float) -> float:
        max_metric = max(float(q_metrics.max()) if q_metrics.size > 0 else 0.0, 1e-12)
        return (value / max_metric) * metric_plot_h

    point_records: List[Dict[str, object]] = []
    line_elements: List[str] = []
    image_overlay_elements: List[str] = []
    sorted_overlay_elements: List[str] = []
    metric_curve_elements: List[str] = []
    metric_text_elements: List[str] = []
    for idx, feat in enumerate(patch_feats):
        x0, y0, x1, y1 = feat.bbox
        patch_rgb = img[y0:y1, x0:x1, :3]
        crop_uri = _patch_crop_to_data_uri(patch_rgb)
        mx = float(mean_points[idx, 0])
        my = float(mean_points[idx, 1])
        dx = float(median_points[idx, 0])
        dy = float(median_points[idx, 1])
        line_elements.append(
            f"<line x1=\"{map_x(mx):.3f}\" y1=\"{map_y(my):.3f}\" "
            f"x2=\"{map_x(dx):.3f}\" y2=\"{map_y(dy):.3f}\" "
            "stroke=\"#7a7a7a\" stroke-opacity=\"0.55\" stroke-width=\"1\" />"
        )
        image_overlay_elements.append(
            f"<rect class=\"patch-rect\" data-patch-id=\"{feat.patch_id}\" x=\"{x0}\" y=\"{y0}\" width=\"{x1 - x0}\" height=\"{y1 - y0}\" />"
        )
        image_overlay_elements.append(
            f"<text class=\"patch-label\" data-patch-id=\"{feat.patch_id}\" x=\"{x0 + 2}\" y=\"{y0 + 10}\">{feat.patch_id}</text>"
        )
        metric_text_elements.append(
            f"<text class=\"metric-label\" data-patch-id=\"{feat.patch_id}\" x=\"{metric_bar_x(feat.patch_id, len(patch_feats)) + 0.5 * metric_bar_w(len(patch_feats)):.3f}\" y=\"{metric_top_pad + metric_plot_h + 16:.3f}\">{feat.patch_id}</text>"
        )
        point_records.append(
            {
                "kind": "mean",
                "cx": map_x(mx),
                "cy": map_y(my),
                "color": "#c1121f",
                "patch_id": feat.patch_id,
                "grid_row": feat.grid_row,
                "grid_col": feat.grid_col,
                "bbox": _format_bbox_text(feat.bbox),
                "valid_area": feat.valid_area,
                "area": feat.area,
                "distance": feat.distance,
                "chrom_q": feat.chrom_q,
                "image": crop_uri,
                "feature_x": mx,
                "feature_y": my,
                "point_label_dx": 6,
                "point_label_dy": -6,
            }
        )
        point_records.append(
            {
                "kind": "median",
                "cx": map_x(dx),
                "cy": map_y(dy),
                "color": "#1d3557",
                "patch_id": feat.patch_id,
                "grid_row": feat.grid_row,
                "grid_col": feat.grid_col,
                "bbox": _format_bbox_text(feat.bbox),
                "valid_area": feat.valid_area,
                "area": feat.area,
                "distance": feat.distance,
                "chrom_q": feat.chrom_q,
                "image": crop_uri,
                "feature_x": dx,
                "feature_y": dy,
                "point_label_dx": 6,
                "point_label_dy": 12,
            }
        )

    for item in sorted_labels:
        patch_id = int(item["patch_id"])
        rank = int(item["rank"])
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["w"])
        h = float(item["h"])
        sorted_overlay_elements.append(
            f"<rect class=\"patch-rect\" data-patch-id=\"{patch_id}\" x=\"{x:.3f}\" y=\"{y:.3f}\" width=\"{w:.3f}\" height=\"{h:.3f}\" />"
        )
        sorted_overlay_elements.append(
            f"<text class=\"patch-label\" data-patch-id=\"{patch_id}\" x=\"{x + 2:.3f}\" y=\"{y + 10:.3f}\">{rank}:{patch_id}</text>"
        )

    if q_metrics.size > 0:
        points = []
        total_count = q_metrics.size
        for feat in patch_feats:
            value = float(feat.chrom_q)
            px = metric_bar_x(feat.patch_id, total_count) + 0.5 * metric_bar_w(total_count)
            py = metric_top_pad + metric_plot_h - metric_bar_h(value)
            points.append(f"{px:.3f},{py:.3f}")
            metric_curve_elements.append(
                f"<rect x=\"{metric_bar_x(feat.patch_id, total_count):.3f}\" y=\"{py:.3f}\" width=\"{metric_bar_w(total_count):.3f}\" height=\"{metric_top_pad + metric_plot_h - py:.3f}\" fill=\"#f4a261\" fill-opacity=\"0.88\" stroke=\"#ffffff\" stroke-width=\"0.5\" />"
            )
            metric_curve_elements.append(
                f"<circle class=\"metric-point\" cx=\"{px:.3f}\" cy=\"{py:.3f}\" r=\"3.2\" />"
            )
        metric_curve_elements.append(
            f"<polyline fill=\"none\" stroke=\"#8b0000\" stroke-width=\"1.4\" points=\"{' '.join(points)}\" />"
        )

    x_ticks = np.linspace(x_min, x_max, num=6)
    y_ticks = np.linspace(y_min, y_max, num=6)

    axis_elements: List[str] = [
        f"<rect x=\"{left_pad:.3f}\" y=\"{top_pad:.3f}\" width=\"{plot_w:.3f}\" height=\"{plot_h:.3f}\" fill=\"#ffffff\" stroke=\"#cfcfcf\" stroke-width=\"1\" />"
    ]
    for tick in x_ticks:
        px = map_x(float(tick))
        axis_elements.append(
            f"<line x1=\"{px:.3f}\" y1=\"{top_pad:.3f}\" x2=\"{px:.3f}\" y2=\"{top_pad + plot_h:.3f}\" stroke=\"#e6e6e6\" stroke-width=\"1\" />"
        )
        axis_elements.append(
            f"<text x=\"{px:.3f}\" y=\"{top_pad + plot_h + 24:.3f}\" text-anchor=\"middle\" font-size=\"12\" fill=\"#555555\">{tick:.4f}</text>"
        )
    for tick in y_ticks:
        py = map_y(float(tick))
        axis_elements.append(
            f"<line x1=\"{left_pad:.3f}\" y1=\"{py:.3f}\" x2=\"{left_pad + plot_w:.3f}\" y2=\"{py:.3f}\" stroke=\"#e6e6e6\" stroke-width=\"1\" />"
        )
        axis_elements.append(
            f"<text x=\"{left_pad - 10:.3f}\" y=\"{py + 4:.3f}\" text-anchor=\"end\" font-size=\"12\" fill=\"#555555\">{tick:.4f}</text>"
        )

    circles: List[str] = []
    point_labels: List[str] = []
    for rec in point_records:
        circles.append(
            "<circle "
            f"cx=\"{float(rec['cx']):.3f}\" cy=\"{float(rec['cy']):.3f}\" r=\"4.5\" "
            f"fill=\"{rec['color']}\" fill-opacity=\"0.92\" stroke=\"#ffffff\" stroke-width=\"0.8\" "
            f"data-kind=\"{escape(str(rec['kind']))}\" "
            f"data-patch-id=\"{int(rec['patch_id'])}\" "
            f"data-grid-row=\"{int(rec['grid_row'])}\" "
            f"data-grid-col=\"{int(rec['grid_col'])}\" "
            f"data-bbox=\"{escape(str(rec['bbox']))}\" "
            f"data-valid-area=\"{int(rec['valid_area'])}\" "
            f"data-area=\"{int(rec['area'])}\" "
            f"data-distance=\"{float(rec['distance']):.6f}\" "
            f"data-chrom-q=\"{float(rec['chrom_q']):.6f}\" "
            f"data-fx=\"{float(rec['feature_x']):.6f}\" "
            f"data-fy=\"{float(rec['feature_y']):.6f}\" "
            f"data-image=\"{escape(str(rec['image']))}\""
            " />"
        )
        point_labels.append(
            "<text "
            f"x=\"{float(rec['cx']) + float(rec['point_label_dx']):.3f}\" "
            f"y=\"{float(rec['cy']) + float(rec['point_label_dy']):.3f}\" "
            f"font-size=\"10\" fill=\"{rec['color']}\" fill-opacity=\"0.9\" "
            f"data-patch-id=\"{int(rec['patch_id'])}\">{int(rec['patch_id'])}</text>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{escape(title)}</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f5f5f5;
      color: #1f1f1f;
    }}
    .page {{
      padding: 20px;
    }}
    .card {{
      background: #ffffff;
      border: 1px solid #dddddd;
      border-radius: 14px;
      padding: 16px 16px 8px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06);
      overflow: auto;
    }}
    .content {{
      display: grid;
      grid-template-columns: minmax(340px, 1fr) minmax(520px, 1.1fr);
      gap: 16px;
      align-items: start;
    }}
    .panel-title {{
      font-size: 14px;
      font-weight: 600;
      margin: 6px 0 10px;
      color: #444444;
    }}
    .title {{
      font-size: 18px;
      font-weight: 600;
      margin-bottom: 10px;
    }}
    .legend {{
      display: flex;
      gap: 20px;
      align-items: center;
      margin-bottom: 10px;
      font-size: 14px;
      color: #444444;
    }}
    .legend span {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }}
    .dot {{
      width: 10px;
      height: 10px;
      border-radius: 999px;
      display: inline-block;
    }}
    .tooltip {{
      position: fixed;
      display: none;
      min-width: 220px;
      max-width: 280px;
      background: rgba(255, 255, 255, 0.98);
      border: 1px solid #d0d0d0;
      border-radius: 10px;
      box-shadow: 0 12px 34px rgba(0, 0, 0, 0.18);
      padding: 10px;
      pointer-events: none;
      z-index: 9999;
      font-size: 13px;
      line-height: 1.45;
    }}
    .tooltip img {{
      width: 96px;
      height: 96px;
      object-fit: contain;
      margin-top: 8px;
      border: 1px solid #e0e0e0;
      background: #fafafa;
    }}
    .xlabel {{
      font-size: 14px;
      fill: #333333;
      font-weight: 500;
    }}
    .ylabel {{
      font-size: 14px;
      fill: #333333;
      font-weight: 500;
    }}
    .img-wrap {{
      width: 100%;
      overflow: auto;
      border: 1px solid #e2e2e2;
      border-radius: 10px;
      background: #fcfcfc;
      min-height: 240px;
    }}
    .img-svg {{
      display: block;
      max-width: 100%;
      height: auto;
    }}
    .patch-rect {{
      fill: rgba(220, 220, 220, 0.04);
      stroke: rgba(217, 217, 217, 0.95);
      stroke-width: 0.7;
      transition: fill 120ms ease, stroke 120ms ease, stroke-width 120ms ease;
    }}
    .patch-rect.active {{
      fill: rgba(220, 53, 69, 0.42);
      stroke: rgba(193, 18, 31, 1.0);
      stroke-width: 3.6;
    }}
    .patch-label {{
      font-size: 7px;
      fill: #ffffff;
      paint-order: stroke;
      stroke: rgba(0, 0, 0, 0.85);
      stroke-width: 1.2;
      stroke-linejoin: round;
      user-select: none;
      pointer-events: none;
      transition: font-size 120ms ease, fill 120ms ease;
    }}
    circle[data-patch-id] {{
      transition: r 120ms ease, stroke-width 120ms ease, opacity 120ms ease;
    }}
    circle.active {{
      stroke: #111111;
      stroke-width: 3.2;
      r: 9.5;
    }}
    text[data-patch-id].active {{
      font-weight: 700;
      fill: #111111;
    }}
    .patch-label.active {{
      font-size: 11px;
      fill: #ffe082;
    }}
    .metric-point {{
      fill: #f4a261;
      stroke: #ffffff;
      stroke-width: 0.8;
    }}
    .metric-label {{
      font-size: 9px;
      text-anchor: middle;
      fill: #555555;
    }}
    .metric-label.active {{
      font-size: 11px;
      font-weight: 700;
      fill: #111111;
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="card">
      <div class="title">{escape(title)}</div>
      <div class="legend">
        <span><i class="dot" style="background:#c1121f;"></i>mean</span>
        <span><i class="dot" style="background:#1d3557;"></i>median</span>
        <span><i class="dot" style="background:#7a7a7a;"></i>line connects the same patch</span>
      </div>
      <div class="content">
        <div>
          <div class="panel-title">patch grid with indices</div>
          <div class="img-wrap">
            <svg class="img-svg" viewBox="0 0 {img_w} {img_h}">
              <image href="{image_uri}" x="0" y="0" width="{img_w}" height="{img_h}" />
              {''.join(image_overlay_elements)}
            </svg>
          </div>
        </div>
        <div>
          <div class="panel-title">mean and median on one axis</div>
          <svg width="{svg_w:.0f}" height="{svg_h:.0f}" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}">
            {''.join(axis_elements)}
            {''.join(line_elements)}
            {''.join(circles)}
            {''.join(point_labels)}
            <text x="{left_pad + plot_w / 2:.3f}" y="{svg_h - 18:.3f}" text-anchor="middle" class="xlabel">{escape(x_label)}</text>
            <text x="24" y="{top_pad + plot_h / 2:.3f}" text-anchor="middle" class="ylabel" transform="rotate(-90 24 {top_pad + plot_h / 2:.3f})">{escape(y_label)}</text>
          </svg>
        </div>
        <div>
          <div class="panel-title">patch-wise RGB projection quantile ratio</div>
          <svg width="{metric_svg_w:.0f}" height="{metric_svg_h:.0f}" viewBox="0 0 {metric_svg_w:.0f} {metric_svg_h:.0f}">
            <rect x="{metric_left_pad:.3f}" y="{metric_top_pad:.3f}" width="{metric_plot_w:.3f}" height="{metric_plot_h:.3f}" fill="#ffffff" stroke="#cfcfcf" stroke-width="1" />
            <line x1="{metric_left_pad:.3f}" y1="{metric_top_pad + metric_plot_h:.3f}" x2="{metric_left_pad + metric_plot_w:.3f}" y2="{metric_top_pad + metric_plot_h:.3f}" stroke="#bdbdbd" stroke-width="1" />
            <line x1="{metric_left_pad:.3f}" y1="{metric_top_pad:.3f}" x2="{metric_left_pad:.3f}" y2="{metric_top_pad + metric_plot_h:.3f}" stroke="#bdbdbd" stroke-width="1" />
            {''.join(metric_curve_elements)}
            {''.join(metric_text_elements)}
            <text x="{metric_left_pad + 0.5 * metric_plot_w:.3f}" y="{metric_svg_h - 10:.3f}" text-anchor="middle" class="xlabel">patch id</text>
            <text x="18" y="{metric_top_pad + 0.5 * metric_plot_h:.3f}" text-anchor="middle" class="ylabel" transform="rotate(-90 18 {metric_top_pad + 0.5 * metric_plot_h:.3f})">(Q90+eps)/(Q10+eps) on proj</text>
          </svg>
        </div>
        <div>
          <div class="panel-title">patches reordered by metric ascending</div>
          <div class="img-wrap">
            <svg class="img-svg" viewBox="0 0 {sorted_w} {sorted_h}">
              <image href="{sorted_uri}" x="0" y="0" width="{sorted_w}" height="{sorted_h}" />
              {''.join(sorted_overlay_elements)}
            </svg>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div id="tooltip" class="tooltip"></div>
  <script>
    const tooltip = document.getElementById("tooltip");
    const points = document.querySelectorAll("circle[data-patch-id]");
    const patchRects = document.querySelectorAll(".patch-rect[data-patch-id]");
    const patchLabels = document.querySelectorAll(".patch-label[data-patch-id], text[data-patch-id]");
    const metricBars = document.querySelectorAll(".metric-label[data-patch-id]");
    function setActivePatch(patchId) {{
      patchRects.forEach((el) => {{
        el.classList.toggle("active", el.dataset.patchId === patchId);
      }});
      patchLabels.forEach((el) => {{
        el.classList.toggle("active", el.dataset.patchId === patchId);
      }});
      points.forEach((el) => {{
        el.classList.toggle("active", el.dataset.patchId === patchId);
      }});
      metricBars.forEach((el) => {{
        el.classList.toggle("active", el.dataset.patchId === patchId);
      }});
    }}
    function showTooltip(evt) {{
      const el = evt.currentTarget;
      setActivePatch(el.dataset.patchId);
      tooltip.innerHTML =
        "<b>" + el.dataset.kind + "</b><br>" +
        "patch_id=" + el.dataset.patchId + "<br>" +
        "grid=(" + el.dataset.gridRow + ", " + el.dataset.gridCol + ")<br>" +
        "bbox=" + el.dataset.bbox + "<br>" +
        "feature=(" + el.dataset.fx + ", " + el.dataset.fy + ")<br>" +
        "valid_area=" + el.dataset.validArea + "/" + el.dataset.area + "<br>" +
        "distance=" + el.dataset.distance + "<br>" +
        "chrom_q=" + el.dataset.chromQ + "<br>" +
        "<img src='" + el.dataset.image + "' alt='patch preview'>";
      tooltip.style.display = "block";
      moveTooltip(evt);
    }}
    function moveTooltip(evt) {{
      const offset = 16;
      tooltip.style.left = (evt.clientX + offset) + "px";
      tooltip.style.top = (evt.clientY + offset) + "px";
    }}
    function hideTooltip() {{
      tooltip.style.display = "none";
      setActivePatch("__none__");
    }}
    points.forEach((pt) => {{
      pt.addEventListener("mouseenter", showTooltip);
      pt.addEventListener("mousemove", moveTooltip);
      pt.addEventListener("mouseleave", hideTooltip);
    }});
  </script>
</body>
</html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def _save_interactive_html(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    mean_points: np.ndarray,
    median_points: np.ndarray,
    out_path: Path,
    title: str,
    feature_mode: str,
) -> None:
    _save_interactive_html_fallback(
        img=img,
        patch_feats=patch_feats,
        mean_points=mean_points,
        median_points=median_points,
        out_path=out_path,
        title=title,
        feature_mode=feature_mode,
    )


def _filtered_patch_distances_by_label(
    rows: Sequence[Dict[str, object]],
) -> Tuple[Dict[str, List[float]], List[Dict[str, object]]]:
    grouped: Dict[str, List[float]] = {"pure": [], "mix": []}
    per_image_rows: List[Dict[str, object]] = []

    for row in rows:
        label = str(row.get("label", "")).strip().lower()
        if label not in grouped:
            continue

        raw_distances = row.get("pair_distances", [])
        distances = np.asarray(raw_distances, dtype=np.float64)
        kept_distances = distances.copy()
        dropped_patch_id: Optional[int] = None
        dropped_distance: Optional[float] = None

        if distances.size > 0:
            if label == "pure":
                dropped_patch_id = int(np.argmax(distances))
            else:
                dropped_patch_id = int(np.argmin(distances))

            dropped_distance = float(distances[dropped_patch_id])
            keep_mask = np.ones(distances.shape[0], dtype=bool)
            keep_mask[dropped_patch_id] = False
            kept_distances = distances[keep_mask]

        grouped[label].extend(float(x) for x in kept_distances.tolist())
        per_image_rows.append(
            {
                "source_name": row.get("source_name", ""),
                "image_name": row.get("image_name", ""),
                "label": label,
                "total_patch_count": int(row.get("total_patch_count", 0)),
                "dropped_patch_id": dropped_patch_id if dropped_patch_id is not None else "",
                "dropped_distance": dropped_distance if dropped_distance is not None else "",
                "kept_patch_count": int(kept_distances.size),
                "kept_distance_mean": float(kept_distances.mean()) if kept_distances.size > 0 else 0.0,
                "kept_distance_median": float(np.median(kept_distances)) if kept_distances.size > 0 else 0.0,
            }
        )

    return grouped, per_image_rows


def _save_label_histograms(
    rows: Sequence[Dict[str, object]],
    output_root: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped, per_image_rows = _filtered_patch_distances_by_label(rows)

    hist_json = output_root / "label_patch_distance_hist.json"
    hist_csv = output_root / "label_patch_distance_hist_per_image.csv"
    hist_png = output_root / "label_patch_distance_hist.png"

    summary_payload: Dict[str, Dict[str, object]] = {}
    for label, values in grouped.items():
        arr = np.asarray(values, dtype=np.float64)
        summary_payload[label] = {
            "patch_count_after_filter": int(arr.size),
            "distance_mean": float(arr.mean()) if arr.size > 0 else 0.0,
            "distance_median": float(np.median(arr)) if arr.size > 0 else 0.0,
            "distance_min": float(arr.min()) if arr.size > 0 else 0.0,
            "distance_max": float(arr.max()) if arr.size > 0 else 0.0,
            "distances": arr.tolist(),
        }

    with hist_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "source_name",
        "image_name",
        "label",
        "total_patch_count",
        "dropped_patch_id",
        "dropped_distance",
        "kept_patch_count",
        "kept_distance_mean",
        "kept_distance_median",
    ]
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for row in per_image_rows:
            writer.writerow({key: row[key] for key in csv_keys})

    pure_values = np.asarray(grouped["pure"], dtype=np.float64)
    mix_values = np.asarray(grouped["mix"], dtype=np.float64)
    combined = np.concatenate([x for x in [pure_values, mix_values] if x.size > 0]) if (pure_values.size > 0 or mix_values.size > 0) else np.zeros((0,), dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=180)
    for ax, label, values, color in [
        (axes[0], "pure", pure_values, "#c1121f"),
        (axes[1], "mix", mix_values, "#1d3557"),
    ]:
        if values.size > 0:
            if combined.size > 1 and float(combined.max()) > float(combined.min()):
                bins = np.linspace(float(combined.min()), float(combined.max()), 41)
            else:
                bins = 20
            ax.hist(values, bins=bins, color=color, alpha=0.85, edgecolor="#ffffff", linewidth=0.5)
        ax.set_title(
            f"{label}: drop {'max' if label == 'pure' else 'min'} per image\n"
            f"count={int(values.size)}"
        )
        ax.set_xlabel("mean-median patch distance")
        ax.set_ylabel("patch count")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)

    fig.suptitle("Patch distance histograms after class-wise per-image filtering", fontsize=12)
    fig.tight_layout()
    fig.savefig(hist_png)
    plt.close(fig)


def _process_single_image(
    image_path: Path,
    gt_label: str,
    source_name: str,
    output_root: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    feature_mode: str,
) -> Dict[str, object]:
    img = _read_image_lossless(image_path)
    disp_img = _normalize_for_display(img, gamma=2.2)

    patch_feats = extract_patch_features_for_vis(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
        feature_mode=feature_mode,
    )

    mean_points = np.asarray([feat.mean_feat for feat in patch_feats], dtype=np.float64)
    median_points = np.asarray([feat.median_feat for feat in patch_feats], dtype=np.float64)
    distances = np.asarray([feat.distance for feat in patch_feats], dtype=np.float64)
    chrom_qs = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)

    case_output_dir = output_root / source_name
    base_name = image_path.stem
    name_suffix = "-blf" if "blf" in source_name.lower() else ""
    title_prefix = (
        f"{source_name} | {base_name} | label={gt_label} | "
        f"feature={feature_mode} | win={win_h}x{win_w} | stride={stride_h}x{stride_w}"
    )
    combo_path = case_output_dir / f"{base_name}{name_suffix}.png"
    html_path = case_output_dir / f"{base_name}{name_suffix}.html"

    _save_summary_figure(
        disp_img=disp_img,
        patch_feats=patch_feats,
        mean_points=mean_points,
        median_points=median_points,
        out_path=combo_path,
        title=title_prefix,
        feature_mode=feature_mode,
    )
    _save_interactive_html(
        img=disp_img,
        patch_feats=patch_feats,
        mean_points=mean_points,
        median_points=median_points,
        out_path=html_path,
        title=title_prefix,
        feature_mode=feature_mode,
    )

    return {
        "source_name": source_name,
        "image_name": image_path.name,
        "image_path": str(image_path),
        "label": gt_label,
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "feature_mode": feature_mode,
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "min_valid_ratio": float(min_valid_ratio),
        "min_valid_pixels": int(min_valid_pixels),
        "total_patch_count": int(len(patch_feats)),
        "distance_mean": float(distances.mean()) if distances.size > 0 else 0.0,
        "distance_median": float(np.median(distances)) if distances.size > 0 else 0.0,
        "distance_max": float(distances.max()) if distances.size > 0 else 0.0,
        "chrom_q_mean": float(chrom_qs.mean()) if chrom_qs.size > 0 else 0.0,
        "chrom_q_median": float(np.median(chrom_qs)) if chrom_qs.size > 0 else 0.0,
        "chrom_q_max": float(chrom_qs.max()) if chrom_qs.size > 0 else 0.0,
        "pair_distances": distances.tolist(),
        "chrom_qs": chrom_qs.tolist(),
        "combo_plot": str(combo_path),
        "interactive_html": str(html_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize sliding-window mean/median feature pairs on one shared axis. "
            "The figure contains the patch grid, mean/median scatter, metric curve, "
            "and sorted patch montage."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
        ],
        help="One or more image directories.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/mean-median-vis/testinput-blf-q-sw"),
        help="Root directory for exported figures and summaries.",
    )
    parser.add_argument("--win_h", type=int, default=16)
    parser.add_argument("--win_w", type=int, default=16)
    parser.add_argument("--stride_h", type=int, default=8)
    parser.add_argument("--stride_w", type=int, default=8)
    parser.add_argument(
        "--feature_mode",
        type=str,
        choices=["rgb_ratio", "rg_bg"],
        default="rg_bg",
        help="Feature definition. rgb_ratio uses [R/(R+G+B), G/(R+G+B)], rg_bg uses [R/G, B/G].",
    )
    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument(
        "--save_label_histograms",
        action="store_true",
        help="Also export pure/mix patch-distance histogram summaries.",
    )
    parser.add_argument("--max_images", type=int, default=0, help="Use first N images from each input dir.")
    parser.add_argument("--random_sample", type=int, default=0, help="Randomly sample N images from each input dir.")
    parser.add_argument("--sample_seed", type=int, default=20260418)
    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")

    rows: List[Dict[str, object]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_path in args.input:
        image_paths = _collect_images(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
        )
        image_paths = [p for p in image_paths if p.suffix.lower() in IMG_SUFFIXES]
        if not image_paths:
            raise RuntimeError(f"No images found under {input_path}")

        source_name = input_path.stem if input_path.is_dir() else input_path.parent.stem
        labels_csv = input_path / "labels.csv" if input_path.is_dir() else input_path.parent / "labels.csv"
        label_map = _load_label_map(labels_csv if labels_csv.exists() else None, image_paths)

        missing_labels = [p.name for p in image_paths if p.name not in label_map]
        if missing_labels:
            raise RuntimeError(
                f"Missing labels for {len(missing_labels)} images under {input_path}. "
                f"Examples: {missing_labels[:10]}"
            )

        for idx, image_path in enumerate(image_paths, start=1):
            row = _process_single_image(
                image_path=image_path,
                gt_label=label_map[image_path.name],
                source_name=source_name,
                output_root=args.output_dir,
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                brightness_low_percentile=args.brightness_low_percentile,
                brightness_high_percentile=args.brightness_high_percentile,
                min_valid_ratio=args.min_valid_ratio,
                min_valid_pixels=args.min_valid_pixels,
                feature_mode=args.feature_mode,
            )
            rows.append(row)

            if idx % 50 == 0 or idx == len(image_paths):
                print(f"processed {idx}/{len(image_paths)} from {source_name}")

    summary_json = args.output_dir / "summary.json"
    summary_csv = args.output_dir / "summary.csv"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "source_name",
        "image_name",
        "image_path",
        "label",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "feature_mode",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "min_valid_ratio",
        "min_valid_pixels",
        "total_patch_count",
        "distance_mean",
        "distance_median",
        "distance_max",
        "chrom_q_mean",
        "chrom_q_median",
        "chrom_q_max",
        "combo_plot",
        "interactive_html",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in csv_keys})

    if args.save_label_histograms:
        _save_label_histograms(rows=rows, output_root=args.output_dir)

    print(f"[Done] exported {len(rows)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
