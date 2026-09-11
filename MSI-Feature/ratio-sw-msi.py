#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise ImportError("Pillow is required for JPG visualization resizing.") from exc


@dataclass
class PatchFeatureVis:
    patch_id: int
    grid_row: int
    grid_col: int
    bbox: Tuple[int, int, int, int]
    area: int
    valid_area: int
    chrom_q: float


DEFAULT_INPUT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/test-data-blf")
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/purecolor-vis/mean-median-vis/test-data-blf-q-sw")
DEFAULT_METRIC_THRESHOLD = 1.5


def _collect_arrays(path: Path, max_images: int, random_sample: int, sample_seed: int) -> List[Path]:
    if path.is_file():
        return [path]

    array_paths = sorted([p for p in path.rglob("*.npy") if p.is_file()])
    if random_sample > 0 and len(array_paths) > random_sample:
        rng = np.random.default_rng(sample_seed)
        keep_idx = sorted(rng.choice(len(array_paths), size=random_sample, replace=False).tolist())
        array_paths = [array_paths[idx] for idx in keep_idx]
    elif max_images > 0:
        array_paths = array_paths[:max_images]
    return array_paths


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


def _projection_quantile_metric(pixels: np.ndarray, eps: float = 1e-12) -> float:
    if pixels.shape[0] == 0:
        return 0.0

    data = pixels.astype(np.float64, copy=False)
    mean_vec = data.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0

    projections = data @ mean_vec / mean_norm
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


def _compute_patch_feature(
    patch: np.ndarray,
) -> Tuple[int, float]:
    pixels = patch.reshape(-1, patch.shape[-1])
    valid_count = int(pixels.shape[0])
    chrom_q = _projection_quantile_metric(pixels)
    return valid_count, chrom_q


def extract_patch_features_for_vis(
    cube: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> List[PatchFeatureVis]:
    h, w = cube.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)

    feats: List[PatchFeatureVis] = []
    patch_id = 0
    for gy, y0 in enumerate(ys):
        for gx, x0 in enumerate(xs):
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)

            patch = cube[y0i:y1, x0i:x1, :]
            valid_area, chrom_q = _compute_patch_feature(
                patch=patch,
            )
            feats.append(
                PatchFeatureVis(
                    patch_id=patch_id,
                    grid_row=gy,
                    grid_col=gx,
                    bbox=(x0i, y0i, x1, y1),
                    area=int((y1 - y0i) * (x1 - x0i)),
                    valid_area=int(valid_area),
                    chrom_q=chrom_q,
                )
            )
            patch_id += 1

    return feats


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


def _load_display_image(array_path: Path, jpg_dir: Path, target_hw: Tuple[int, int]) -> np.ndarray:
    key = _jpg_key_from_array_name(array_path.name)
    jpg_path = jpg_dir / f"{key}.jpg"
    if not jpg_path.exists():
        raise FileNotFoundError(f"Missing JPG for {array_path.name}: {jpg_path}")

    target_h, target_w = target_hw
    with Image.open(jpg_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def _draw_patch_grid_on_ax(ax, img: np.ndarray, patch_feats: Sequence[PatchFeatureVis], title: str) -> None:
    ax.imshow(img)
    h, w = img.shape[:2]
    y_edges = sorted({0, h} | {int(feat.bbox[1]) for feat in patch_feats} | {int(feat.bbox[3]) for feat in patch_feats})
    x_edges = sorted({0, w} | {int(feat.bbox[0]) for feat in patch_feats} | {int(feat.bbox[2]) for feat in patch_feats})
    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for feat in patch_feats:
        x0, y0, _, _ = feat.bbox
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


def _pure_patch_indices(patch_feats: Sequence[PatchFeatureVis], metric_threshold: float) -> np.ndarray:
    q_metrics = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)
    return np.where(q_metrics < metric_threshold)[0]


def _pixel_coverage_mask(
    image_shape: Sequence[int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    selected_patch_indices: Sequence[int],
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    pixel_mask = np.zeros((h, w), dtype=bool)
    for idx in selected_patch_indices:
        idx = int(idx)
        if idx < 0 or idx >= len(patch_bboxes):
            continue
        x0, y0, x1, y1 = patch_bboxes[idx]
        pixel_mask[y0:y1, x0:x1] = True
    return pixel_mask


def _draw_overlay_on_ax(ax, disp_img: np.ndarray, pixel_mask: np.ndarray, title: str) -> None:
    h, w = disp_img.shape[:2]
    ax.imshow(disp_img)
    if pixel_mask.any():
        overlay = np.zeros((h, w, 4), dtype=np.float32)
        overlay[pixel_mask, 0] = 1.0
        overlay[pixel_mask, 3] = 0.30
        ax.imshow(overlay)
    ax.set_title(title)
    ax.set_axis_off()


def _draw_quantile_metric_on_ax(ax, patch_feats: Sequence[PatchFeatureVis], title: str) -> None:
    patch_ids = np.asarray([feat.patch_id for feat in patch_feats], dtype=np.int64)
    q_metrics = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)
    if q_metrics.size > 0:
        ax.plot(patch_ids, q_metrics, color="#8b0000", linewidth=1.2, marker="o", markersize=3.0, alpha=0.92)
        ax.bar(patch_ids, q_metrics, color="#f4a261", width=0.72, edgecolor="#ffffff", linewidth=0.4, alpha=0.88)
    ax.set_xlabel("patch id")
    ax.set_ylabel("(Q90(proj)+eps)/(Q10(proj)+eps)")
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


def _sorted_patch_boundary_rank(
    patch_feats: Sequence[PatchFeatureVis],
    metric_threshold: float,
) -> int:
    sorted_feats = sorted(patch_feats, key=lambda feat: (float(feat.chrom_q), int(feat.patch_id)))
    return int(sum(1 for feat in sorted_feats if float(feat.chrom_q) < metric_threshold))


def _build_sorted_patch_montage(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
) -> Tuple[np.ndarray, List[Dict[str, float]], Dict[str, int]]:
    if not patch_feats:
        return np.zeros((1, 1, 3), dtype=np.float32), [], {"tile_h": 1, "tile_w": 1, "n_cols": 1, "n_rows": 1}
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
                "x": float(left),
                "y": float(top),
                "w": float(pw),
                "h": float(ph),
                "row": float(row),
                "col": float(col),
                "chrom_q": float(feat.chrom_q),
            }
        )
    layout = {"tile_h": int(tile_h), "tile_w": int(tile_w), "n_cols": int(n_cols), "n_rows": int(n_rows)}
    return montage, labels, layout


def _draw_sorted_patch_montage_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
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


def _save_summary_figure(
    disp_img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    pure_pixel_mask: np.ndarray,
    pure_patch_ratio: float,
    metric_threshold: float,
    out_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(19.5, 13.6), dpi=180)
    flat_axes = axes.ravel()
    _draw_patch_grid_on_ax(flat_axes[0], disp_img, patch_feats, "image patch grid with indices")
    _draw_quantile_metric_on_ax(flat_axes[1], patch_feats, f"MSI projection quantile ratio per patch\nthreshold={metric_threshold:.4f}")
    _draw_overlay_on_ax(flat_axes[2], disp_img, pure_pixel_mask, f"Overlay: pure patch ratio = {pure_patch_ratio:.4f}")
    _draw_sorted_patch_montage_on_ax(
        flat_axes[3],
        disp_img,
        patch_feats,
        metric_threshold=metric_threshold,
        title="patches reordered by metric ascending (rank:patch_id)",
    )

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _patch_crop_to_data_uri(patch_rgb: np.ndarray) -> str:
    import base64
    import io

    buf = io.BytesIO()
    patch_u8 = np.clip(np.round(np.asarray(patch_rgb) * 255.0), 0, 255).astype(np.uint8, copy=False)
    Image.fromarray(patch_u8).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _format_bbox_text(bbox: Sequence[int]) -> str:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    return f"(x0={x0}, y0={y0}, x1={x1}, y1={y1})"


def _save_interactive_html(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeatureVis],
    pure_patch_ids: Sequence[int],
    pure_patch_ratio: float,
    metric_threshold: float,
    out_path: Path,
    title: str,
) -> None:
    image_uri = _patch_crop_to_data_uri(img)
    img_h, img_w = img.shape[:2]
    q_metrics = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)
    sorted_montage, sorted_labels, sorted_layout = _build_sorted_patch_montage(img=img, patch_feats=patch_feats)
    sorted_uri = _patch_crop_to_data_uri(sorted_montage)
    sorted_h, sorted_w = sorted_montage.shape[:2]
    sorted_boundary_rank = _sorted_patch_boundary_rank(patch_feats, metric_threshold=metric_threshold)
    pure_set = {int(idx) for idx in pure_patch_ids}
    metric_svg_w = 920.0
    metric_svg_h = 340.0
    metric_left_pad = 64.0
    metric_right_pad = 22.0
    metric_top_pad = 26.0
    metric_bottom_pad = 52.0
    metric_plot_w = metric_svg_w - metric_left_pad - metric_right_pad
    metric_plot_h = metric_svg_h - metric_top_pad - metric_bottom_pad

    def metric_bar_x(pid: int, total_count: int) -> float:
        step = metric_plot_w / max(total_count, 1)
        return metric_left_pad + pid * step + 0.08 * step

    def metric_bar_w(total_count: int) -> float:
        step = metric_plot_w / max(total_count, 1)
        return max(1.0, 0.84 * step)

    def metric_bar_h(value: float) -> float:
        return value / max(float(q_metrics.max()) if q_metrics.size > 0 else 0.0, 1e-12) * metric_plot_h

    image_overlay_elements: List[str] = []
    sorted_overlay_elements: List[str] = []
    metric_curve_elements: List[str] = []
    metric_text_elements: List[str] = []
    sorted_boundary_elements: List[str] = []

    for feat in patch_feats:
        x0, y0, x1, y1 = feat.bbox
        patch_rgb = img[y0:y1, x0:x1, :3]
        image_overlay_elements.append(f"<rect class=\"patch-rect{' pure' if feat.patch_id in pure_set else ''}\" data-patch-id=\"{feat.patch_id}\" x=\"{x0}\" y=\"{y0}\" width=\"{x1 - x0}\" height=\"{y1 - y0}\" />")
        image_overlay_elements.append(f"<text class=\"patch-label\" data-patch-id=\"{feat.patch_id}\" x=\"{x0 + 2}\" y=\"{y0 + 10}\">{feat.patch_id}</text>")
        metric_text_elements.append(f"<text class=\"metric-label\" data-patch-id=\"{feat.patch_id}\" x=\"{metric_bar_x(feat.patch_id, len(patch_feats)) + 0.5 * metric_bar_w(len(patch_feats)):.3f}\" y=\"{metric_top_pad + metric_plot_h + 16:.3f}\">{feat.patch_id}</text>")

    for item in sorted_labels:
        patch_id = int(item["patch_id"])
        rank = int(item["rank"])
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["w"])
        h = float(item["h"])
        sorted_overlay_elements.append(f"<rect class=\"patch-rect{' pure' if patch_id in pure_set else ''}\" data-patch-id=\"{patch_id}\" x=\"{x:.3f}\" y=\"{y:.3f}\" width=\"{w:.3f}\" height=\"{h:.3f}\" />")
        sorted_overlay_elements.append(f"<text class=\"patch-label\" data-patch-id=\"{patch_id}\" x=\"{x + 2:.3f}\" y=\"{y + 10:.3f}\">{rank}:{patch_id}</text>")

    if 0 < sorted_boundary_rank < len(sorted_labels):
        first_mix = sorted_labels[sorted_boundary_rank]
        line_x = float(first_mix["x"])
        line_y = float(first_mix["y"])
        sorted_boundary_elements.append(
            f"<line x1=\"{line_x:.3f}\" y1=\"{line_y:.3f}\" x2=\"{line_x:.3f}\" y2=\"{line_y + float(sorted_layout['tile_h']):.3f}\" "
            f"stroke=\"#c1121f\" stroke-width=\"3\" stroke-dasharray=\"8 5\" />"
        )
        sorted_boundary_elements.append(
            f"<text x=\"{line_x + 3.0:.3f}\" y=\"{max(10.0, line_y - 4.0):.3f}\" font-size=\"10\" fill=\"#c1121f\">threshold={metric_threshold:.2f} -&gt; mix starts</text>"
        )

    if q_metrics.size > 0:
        points = []
        total_count = q_metrics.size
        for feat in patch_feats:
            value = float(feat.chrom_q)
            px = metric_bar_x(feat.patch_id, total_count) + 0.5 * metric_bar_w(total_count)
            py = metric_top_pad + metric_plot_h - metric_bar_h(value)
            points.append(f"{px:.3f},{py:.3f}")
            metric_curve_elements.append(f"<rect x=\"{metric_bar_x(feat.patch_id, total_count):.3f}\" y=\"{py:.3f}\" width=\"{metric_bar_w(total_count):.3f}\" height=\"{metric_top_pad + metric_plot_h - py:.3f}\" fill=\"#f4a261\" fill-opacity=\"0.88\" stroke=\"#ffffff\" stroke-width=\"0.5\" />")
            metric_curve_elements.append(f"<circle class=\"metric-point\" cx=\"{px:.3f}\" cy=\"{py:.3f}\" r=\"3.2\" />")
        metric_curve_elements.append(f"<polyline fill=\"none\" stroke=\"#8b0000\" stroke-width=\"1.4\" points=\"{' '.join(points)}\" />")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f5f5f5; color: #1f1f1f; }}
    .page {{ padding: 20px; }}
    .card {{ background: #ffffff; border: 1px solid #dddddd; border-radius: 14px; padding: 16px 16px 8px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06); overflow: auto; }}
    .content {{ display: grid; grid-template-columns: minmax(340px, 1fr) minmax(520px, 1.1fr); gap: 16px; align-items: start; }}
    .panel-title {{ font-size: 14px; font-weight: 600; margin: 6px 0 10px; color: #444444; }}
    .title {{ font-size: 18px; font-weight: 600; margin-bottom: 10px; }}
    .legend {{ display: flex; gap: 20px; align-items: center; margin-bottom: 10px; font-size: 14px; color: #444444; }}
    .legend span {{ display: inline-flex; align-items: center; gap: 8px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 999px; display: inline-block; }}
    .tooltip {{ position: fixed; display: none; min-width: 220px; max-width: 280px; background: rgba(255, 255, 255, 0.98); border: 1px solid #d0d0d0; border-radius: 10px; box-shadow: 0 12px 34px rgba(0, 0, 0, 0.18); padding: 10px; pointer-events: none; z-index: 9999; font-size: 13px; line-height: 1.45; }}
    .tooltip img {{ width: 96px; height: 96px; object-fit: contain; margin-top: 8px; border: 1px solid #e0e0e0; background: #fafafa; }}
    .xlabel, .ylabel {{ font-size: 14px; fill: #333333; font-weight: 500; }}
    .img-wrap {{ width: 100%; overflow: auto; border: 1px solid #e2e2e2; border-radius: 10px; background: #fcfcfc; min-height: 240px; }}
    .img-svg {{ display: block; max-width: 100%; height: auto; }}
    .patch-rect {{ fill: rgba(220, 220, 220, 0.04); stroke: rgba(217, 217, 217, 0.95); stroke-width: 0.7; transition: fill 120ms ease, stroke 120ms ease, stroke-width 120ms ease; }}
    .patch-rect.pure {{ fill: rgba(220, 53, 69, 0.26); stroke: rgba(193, 18, 31, 0.9); stroke-width: 1.4; }}
    .patch-rect.active {{ fill: rgba(220, 53, 69, 0.42); stroke: rgba(193, 18, 31, 1.0); stroke-width: 3.6; }}
    .patch-label {{ font-size: 7px; fill: #ffffff; paint-order: stroke; stroke: rgba(0, 0, 0, 0.85); stroke-width: 1.2; stroke-linejoin: round; user-select: none; pointer-events: none; transition: font-size 120ms ease, fill 120ms ease; }}
    text[data-patch-id].active {{ font-weight: 700; fill: #111111; }}
    .patch-label.active {{ font-size: 11px; fill: #ffe082; }}
    .metric-point {{ fill: #f4a261; stroke: #ffffff; stroke-width: 0.8; }}
    .metric-label {{ font-size: 9px; text-anchor: middle; fill: #555555; }}
    .metric-label.active {{ font-size: 11px; font-weight: 700; fill: #111111; }}
  </style>
</head>
<body>
  <div class="page">
    <div class="card">
      <div class="title">{title}</div>
      <div class="legend">
        <span><i class="dot" style="background:#c1121f;"></i>pure patch: q &lt; {metric_threshold:.4f}</span>
        <span>pure patch ratio = {pure_patch_ratio:.4f}</span>
      </div>
      <div class="content">
        <div>
          <div class="panel-title">patch grid with indices</div>
          <div class="img-wrap"><svg class="img-svg" viewBox="0 0 {img_w} {img_h}"><image href="{image_uri}" x="0" y="0" width="{img_w}" height="{img_h}" />{''.join(image_overlay_elements)}</svg></div>
        </div>
        <div>
          <div class="panel-title">patch-wise MSI projection quantile ratio</div>
          <svg width="{metric_svg_w:.0f}" height="{metric_svg_h:.0f}" viewBox="0 0 {metric_svg_w:.0f} {metric_svg_h:.0f}"><rect x="{metric_left_pad:.3f}" y="{metric_top_pad:.3f}" width="{metric_plot_w:.3f}" height="{metric_plot_h:.3f}" fill="#ffffff" stroke="#cfcfcf" stroke-width="1" /><line x1="{metric_left_pad:.3f}" y1="{metric_top_pad + metric_plot_h:.3f}" x2="{metric_left_pad + metric_plot_w:.3f}" y2="{metric_top_pad + metric_plot_h:.3f}" stroke="#bdbdbd" stroke-width="1" /><line x1="{metric_left_pad:.3f}" y1="{metric_top_pad:.3f}" x2="{metric_left_pad:.3f}" y2="{metric_top_pad + metric_plot_h:.3f}" stroke="#bdbdbd" stroke-width="1" />{''.join(metric_curve_elements)}{''.join(metric_text_elements)}<line x1="{metric_left_pad:.3f}" y1="{metric_top_pad + metric_plot_h - metric_bar_h(metric_threshold):.3f}" x2="{metric_left_pad + metric_plot_w:.3f}" y2="{metric_top_pad + metric_plot_h - metric_bar_h(metric_threshold):.3f}" stroke="#c1121f" stroke-dasharray="6 4" stroke-width="1.5" /><text x="{metric_left_pad + metric_plot_w - 8:.3f}" y="{metric_top_pad + metric_plot_h - metric_bar_h(metric_threshold) - 6:.3f}" text-anchor="end" font-size="12" fill="#c1121f">threshold={metric_threshold:.4f}</text><text x="{metric_left_pad + 0.5 * metric_plot_w:.3f}" y="{metric_svg_h - 10:.3f}" text-anchor="middle" class="xlabel">patch id</text><text x="18" y="{metric_top_pad + 0.5 * metric_plot_h:.3f}" text-anchor="middle" class="ylabel" transform="rotate(-90 18 {metric_top_pad + 0.5 * metric_plot_h:.3f})">(Q90+eps)/(Q10+eps) on proj</text></svg>
        </div>
        <div>
          <div class="panel-title">overlay of pure patches</div>
          <div class="img-wrap"><svg class="img-svg" viewBox="0 0 {img_w} {img_h}"><image href="{image_uri}" x="0" y="0" width="{img_w}" height="{img_h}" />{''.join(image_overlay_elements)}</svg></div>
        </div>
        <div>
          <div class="panel-title">patches reordered by metric ascending</div>
          <div class="img-wrap"><svg class="img-svg" viewBox="0 0 {sorted_w} {sorted_h}"><image href="{sorted_uri}" x="0" y="0" width="{sorted_w}" height="{sorted_h}" />{''.join(sorted_overlay_elements)}{''.join(sorted_boundary_elements)}</svg></div>
        </div>
      </div>
    </div>
  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def _filtered_patch_distances_by_label(rows: Sequence[Dict[str, object]]) -> Tuple[Dict[str, List[float]], List[Dict[str, object]]]:
    grouped: Dict[str, List[float]] = {"pure": [], "mix": []}
    per_image_rows: List[Dict[str, object]] = []
    for row in rows:
        label = str(row.get("label", "")).strip().lower()
        if label not in grouped:
            continue
        distances = np.asarray(row.get("pair_distances", []), dtype=np.float64)
        kept_distances = distances.copy()
        dropped_patch_id: Optional[int] = None
        dropped_distance: Optional[float] = None
        if distances.size > 0:
            dropped_patch_id = int(np.argmax(distances) if label == "pure" else np.argmin(distances))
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


def _save_label_histograms(rows: Sequence[Dict[str, object]], output_root: Path) -> None:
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
    hist_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_keys = ["source_name", "image_name", "label", "total_patch_count", "dropped_patch_id", "dropped_distance", "kept_patch_count", "kept_distance_mean", "kept_distance_median"]
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for row in per_image_rows:
            writer.writerow({key: row[key] for key in csv_keys})

    pure_values = np.asarray(grouped["pure"], dtype=np.float64)
    mix_values = np.asarray(grouped["mix"], dtype=np.float64)
    combined = np.concatenate([x for x in [pure_values, mix_values] if x.size > 0]) if (pure_values.size > 0 or mix_values.size > 0) else np.zeros((0,), dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=180)
    for ax, label, values, color in [(axes[0], "pure", pure_values, "#c1121f"), (axes[1], "mix", mix_values, "#1d3557")]:
        if values.size > 0:
            bins = np.linspace(float(combined.min()), float(combined.max()), 41) if combined.size > 1 and float(combined.max()) > float(combined.min()) else 20
            ax.hist(values, bins=bins, color=color, alpha=0.85, edgecolor="#ffffff", linewidth=0.5)
        ax.set_title(f"{label}: drop {'max' if label == 'pure' else 'min'} per image\ncount={int(values.size)}")
        ax.set_xlabel("mean-median patch distance")
        ax.set_ylabel("patch count")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    fig.suptitle("MSI patch distance histograms after class-wise per-image filtering", fontsize=12)
    fig.tight_layout()
    fig.savefig(hist_png)
    plt.close(fig)


def _process_single_image(
    array_path: Path,
    gt_label: str,
    source_name: str,
    jpg_dir: Path,
    output_root: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    metric_threshold: float,
) -> Dict[str, object]:
    cube = np.load(array_path)
    if cube.ndim != 3 or cube.shape[-1] != 9:
        raise ValueError(f"Expected MSI cube with shape [H, W, 9], got {cube.shape} from {array_path}")

    cube_norm = _normalize_cube(cube)
    disp_img = _load_display_image(array_path, jpg_dir, cube.shape[:2])
    patch_feats = extract_patch_features_for_vis(
        cube=cube_norm,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    chrom_qs = np.asarray([feat.chrom_q for feat in patch_feats], dtype=np.float64)
    pure_patch_idx = _pure_patch_indices(patch_feats, metric_threshold=metric_threshold)
    patch_bboxes = [feat.bbox for feat in patch_feats]
    pure_pixel_mask = _pixel_coverage_mask(cube.shape[:2], patch_bboxes, pure_patch_idx.tolist())
    pure_patch_ratio = _safe_div(float(pure_patch_idx.size), float(len(patch_feats)))
    pure_area_ratio = _safe_div(float(np.sum(pure_pixel_mask)), float(cube.shape[0] * cube.shape[1]))

    case_output_dir = output_root / source_name
    base_name = array_path.stem
    title_prefix = f"{source_name} | {base_name} | label={gt_label} | q-threshold={metric_threshold:.4f} | win={win_h}x{win_w} | stride={stride_h}x{stride_w}"
    combo_path = case_output_dir / f"{base_name}.png"
    html_path = case_output_dir / f"{base_name}.html"

    _save_summary_figure(
        disp_img=disp_img,
        patch_feats=patch_feats,
        pure_pixel_mask=pure_pixel_mask,
        pure_patch_ratio=pure_patch_ratio,
        metric_threshold=metric_threshold,
        out_path=combo_path,
        title=title_prefix,
    )
    _save_interactive_html(
        img=disp_img,
        patch_feats=patch_feats,
        pure_patch_ids=pure_patch_idx.tolist(),
        pure_patch_ratio=pure_patch_ratio,
        metric_threshold=metric_threshold,
        out_path=html_path,
        title=title_prefix,
    )

    return {
        "source_name": source_name,
        "image_name": array_path.name,
        "image_path": str(array_path),
        "label": gt_label,
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "metric_threshold": float(metric_threshold),
        "total_patch_count": int(len(patch_feats)),
        "chrom_q_mean": float(chrom_qs.mean()) if chrom_qs.size > 0 else 0.0,
        "chrom_q_median": float(np.median(chrom_qs)) if chrom_qs.size > 0 else 0.0,
        "chrom_q_max": float(chrom_qs.max()) if chrom_qs.size > 0 else 0.0,
        "pure_patch_ratio": pure_patch_ratio,
        "pure_area_ratio": pure_area_ratio,
        "pure_patch_count": int(pure_patch_idx.size),
        "pure_patch_ids": pure_patch_idx.tolist(),
        "chrom_qs": chrom_qs.tolist(),
        "combo_plot": str(combo_path),
        "interactive_html": str(html_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize sliding-window mean/median feature pairs for 9-channel MSI arrays. "
            "Display uses matching JPGs resized to the MSI spatial shape."
        )
    )
    parser.add_argument("--input", type=Path, nargs="+", default=[DEFAULT_INPUT], help="One or more MSI .npy directories or files.")
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR, help="Directory containing JPGs named like IMGYYYY....jpg.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT, help="Root directory for exported figures and summaries.")
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--metric_threshold", type=float, default=DEFAULT_METRIC_THRESHOLD)
    parser.add_argument("--save_label_histograms", action="store_true", help="Also export pure/mix patch-distance histogram summaries.")
    parser.add_argument("--max_images", type=int, default=0, help="Use first N images from each input dir.")
    parser.add_argument("--random_sample", type=int, default=0, help="Randomly sample N images from each input dir.")
    parser.add_argument("--sample_seed", type=int, default=20260428)
    args = parser.parse_args()

    if args.win_h <= 0 or args.win_w <= 0:
        raise ValueError("--win_h and --win_w must be > 0")
    if args.stride_h <= 0 or args.stride_w <= 0:
        raise ValueError("--stride_h and --stride_w must be > 0")
    if args.max_images < 0 or args.random_sample < 0:
        raise ValueError("--max_images and --random_sample must be >= 0")
    if not args.jpg_dir.is_dir():
        raise FileNotFoundError(f"--jpg_dir not found: {args.jpg_dir}")

    rows: List[Dict[str, object]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_path in args.input:
        array_paths = _collect_arrays(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
        )
        if not array_paths:
            raise RuntimeError(f"No .npy arrays found under {input_path}")

        source_name = input_path.stem if input_path.is_dir() else input_path.parent.stem
        labels_csv = input_path / "labels.csv" if input_path.is_dir() else input_path.parent / "labels.csv"
        label_map = _load_label_map(labels_csv if labels_csv.exists() else None, array_paths)
        missing_labels = [p.name for p in array_paths if p.name not in label_map]
        if missing_labels:
            raise RuntimeError(f"Missing labels for {len(missing_labels)} arrays under {input_path}. Examples: {missing_labels[:10]}")

        for idx, array_path in enumerate(array_paths, start=1):
            row = _process_single_image(
                array_path=array_path,
                gt_label=label_map[array_path.name],
                source_name=source_name,
                jpg_dir=args.jpg_dir,
                output_root=args.output_dir,
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                metric_threshold=args.metric_threshold,
            )
            rows.append(row)
            if idx % 25 == 0 or idx == len(array_paths):
                print(f"processed {idx}/{len(array_paths)} from {source_name}")

    summary_json = args.output_dir / "summary.json"
    summary_csv = args.output_dir / "summary.csv"
    summary_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_keys = [
        "source_name",
        "image_name",
        "image_path",
        "label",
        "win_h",
        "win_w",
        "stride_h",
        "stride_w",
        "metric_threshold",
        "total_patch_count",
        "chrom_q_mean",
        "chrom_q_median",
        "chrom_q_max",
        "pure_patch_ratio",
        "pure_area_ratio",
        "pure_patch_count",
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
