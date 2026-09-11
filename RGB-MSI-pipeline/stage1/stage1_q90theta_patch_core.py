#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


DEFAULT_INPUTS = (
    Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/mix color-blf"),
    Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/pure color-blf"),
)
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage1/results/stage1_q90theta_patch_visualization")
DEFAULT_CHANNEL_COMBOS = ("123", "456", "789", "147", "258", "369")
DEFAULT_BRIGHT_REPORT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/vis/msi_range_issue_report.txt")


@dataclass
class PatchFeature:
    patch_id: int
    bbox: Tuple[int, int, int, int]
    metric: float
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


def _parse_channel_combo(raw: str) -> Tuple[int, int, int]:
    token = raw.replace(",", "").strip()
    if len(token) != 3 or any(ch not in "123456789" for ch in token):
        raise ValueError(f"Invalid channel combo: {raw}")
    combo = tuple(int(ch) for ch in token)
    if len(set(combo)) != 3:
        raise ValueError(f"Channel combo must contain 3 distinct channels: {raw}")
    return combo


def _combo_token(combo: Sequence[int]) -> str:
    return "".join(str(int(ch)) for ch in combo)


def _parse_combo_metric_thresholds(
    raw_items: Optional[Sequence[str]],
    combos: Sequence[Tuple[int, int, int]],
    default_threshold: float,
) -> Dict[str, float]:
    threshold_map = {_combo_token(combo): float(default_threshold) for combo in combos}
    if not raw_items:
        return threshold_map
    valid_tokens = set(threshold_map.keys())
    for raw in raw_items:
        token = str(raw).strip()
        if ":" not in token:
            raise ValueError(f"Invalid combo threshold spec: {raw}. Use forms like 123:2.5 or 1,2,3:2.5")
        combo_raw, threshold_raw = token.split(":", 1)
        combo_token = _combo_token(_parse_channel_combo(combo_raw))
        if combo_token not in valid_tokens:
            raise ValueError(f"Combo threshold provided for {combo_token}, but it is not present in --channel_combos")
        threshold_map[combo_token] = float(threshold_raw)
    return threshold_map


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage1-only pure patch selection for 9-channel MSI using L2 normalization and "
            "Q90(theta) as the patch metric, where theta is the angular error of each pixel "
            "to the patch mean direction."
        )
    )
    parser.add_argument("--input", type=Path, nargs="+", default=list(DEFAULT_INPUTS))
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--channel_combos", nargs="+", default=list(DEFAULT_CHANNEL_COMBOS))
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--metric_threshold", type=float, default=2.5)
    parser.add_argument("--combo_metric_thresholds", nargs="+", default=None)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260429)
    parser.add_argument("--workers", type=int, default=max(os.cpu_count() or 1, 1))
    parser.add_argument("--exclude_bright_report", type=Path, default=DEFAULT_BRIGHT_REPORT)
    return parser


def _l2_normalize_pixels(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    data = pixels.astype(np.float64, copy=False)
    denom = np.linalg.norm(data, axis=1, keepdims=True)
    safe = np.where(denom > eps, denom, 1.0)
    out = data / safe
    out[denom[:, 0] <= eps] = 0.0
    return out


def _q90_theta_metric(pixels: np.ndarray, eps: float = 1e-12) -> float:
    if pixels.shape[0] == 0:
        return 0.0
    chroma = _l2_normalize_pixels(pixels, eps=eps)
    mean_vec = chroma.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 180.0
    mean_dir = mean_vec / mean_norm
    cosines = np.clip(chroma @ mean_dir, -1.0, 1.0)
    theta = np.degrees(np.arccos(cosines))
    return float(np.percentile(theta, 90.0))


def _patch_selected_coord(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    chroma = _l2_normalize_pixels(pixels, eps=eps)
    mean_vec = chroma.mean(axis=0)
    return mean_vec[:2].astype(np.float64, copy=True)


def _extract_patch_features(
    cube_3ch: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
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
                    metric=_q90_theta_metric(pixels),
                    coord=_patch_selected_coord(pixels),
                )
            )
            patch_id += 1
    return feats


def _threshold_patch_ids(q_metrics: np.ndarray, metric_threshold: float) -> np.ndarray:
    return np.where(q_metrics < metric_threshold)[0]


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


def _make_overlay(pixel_mask: np.ndarray) -> np.ndarray:
    overlay = np.zeros((pixel_mask.shape[0], pixel_mask.shape[1], 4), dtype=np.float32)
    overlay[pixel_mask, 0] = 1.0
    overlay[pixel_mask, 3] = 0.30
    return overlay


def _safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def _evaluate_feature(
    patch_feats: Sequence[PatchFeature],
    image_shape: Sequence[int],
    metric_threshold: float,
) -> Dict[str, object]:
    q_metrics = np.asarray([feat.metric for feat in patch_feats], dtype=np.float64)
    patch_bboxes = [feat.bbox for feat in patch_feats]
    threshold_idx = _threshold_patch_ids(q_metrics=q_metrics, metric_threshold=metric_threshold)
    pure_pixel_mask = _pixel_coverage_mask(image_shape=image_shape, patch_bboxes=patch_bboxes, selected_patch_indices=threshold_idx.tolist())
    total_patch_count = int(q_metrics.size)
    threshold_patch_count = int(threshold_idx.size)
    pure_area = float(np.sum(pure_pixel_mask))
    total_area = float(int(image_shape[0]) * int(image_shape[1]))
    return {
        "threshold_patch_ids": threshold_idx.tolist(),
        "threshold_patch_count": threshold_patch_count,
        "total_patch_count": total_patch_count,
        "pure_patch_ratio": _safe_div(threshold_patch_count, total_patch_count),
        "pure_area_ratio": _safe_div(pure_area, total_area),
        "pure_pixel_mask": pure_pixel_mask,
    }


def _draw_patch_grid_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence[PatchFeature],
    selected_patch_ids: Sequence[int],
    title: str,
    highlight_selected: bool,
) -> None:
    patch_bboxes = [feat.bbox for feat in patch_feats]
    ax.imshow(img)
    h, w = img.shape[:2]
    y_edges = sorted({0, h} | {int(b[1]) for b in patch_bboxes} | {int(b[3]) for b in patch_bboxes})
    x_edges = sorted({0, w} | {int(b[0]) for b in patch_bboxes} | {int(b[2]) for b in patch_bboxes})
    keep = {int(idx) for idx in selected_patch_ids}
    metric_by_id = {int(feat.patch_id): float(feat.metric) for feat in patch_feats}
    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.45, alpha=0.9)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.45, alpha=0.9)
    for feat in patch_feats:
        x0, y0, x1, y1 = feat.bbox
        selected = int(feat.patch_id) in keep
        color = "#c1121f" if (highlight_selected and selected) else "#e0e1dd"
        lw = 1.5 if (highlight_selected and selected) else 0.55
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=color, linewidth=lw, alpha=0.95)
        ax.text(
            x0 + 1.5,
            y0 + 4.5,
            f"{int(feat.patch_id)}:{metric_by_id[int(feat.patch_id)]:.2f}",
            color="#f8f9fa",
            fontsize=5.0,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.6), "edgecolor": "none", "pad": 0.35},
        )
    ax.set_title(title)
    ax.set_axis_off()


def _draw_overlay_on_ax(ax, disp_img: np.ndarray, pixel_mask: np.ndarray, title: str) -> None:
    ax.imshow(disp_img)
    if pixel_mask.any():
        ax.imshow(_make_overlay(pixel_mask))
    ax.set_title(title)
    ax.set_axis_off()


def _build_sorted_patch_montage(
    img: np.ndarray,
    patch_feats: Sequence[PatchFeature],
) -> Tuple[np.ndarray, List[Dict[str, float]], Dict[str, int]]:
    if not patch_feats:
        return np.zeros((1, 1, 3), dtype=np.float32), [], {"tile_h": 1, "tile_w": 1, "n_cols": 1, "n_rows": 1}
    sorted_feats = sorted(patch_feats, key=lambda feat: (float(feat.metric), int(feat.patch_id)))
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
                "metric": float(feat.metric),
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
    boundary_rank = int(sum(1 for feat in patch_feats if float(feat.metric) < metric_threshold))
    for item in labels:
        x = float(item["x"])
        y = float(item["y"])
        w = float(item["w"])
        h = float(item["h"])
        selected = int(item["rank"]) < boundary_rank
        color = "#c1121f" if selected else "#d9d9d9"
        lw = 1.2 if selected else 0.45
        ax.plot([x, x + w, x + w, x, x], [y, y, y + h, y + h, y], color=color, linewidth=lw, alpha=0.95)
        ax.text(
            x + 1.0,
            y + 4.0,
            f"{int(item['rank'])}:{int(item['patch_id'])} {item['metric']:.2f}",
            color="#f8f9fa",
            fontsize=4.7,
            ha="left",
            va="top",
            bbox={"facecolor": (0.0, 0.0, 0.0, 0.56), "edgecolor": "none", "pad": 0.32},
        )
    if 0 < boundary_rank < len(labels):
        first_mix = labels[boundary_rank]
        line_x = float(first_mix["x"])
        line_y0 = 0.0
        line_y1 = float(layout["n_rows"] * layout["tile_h"])
        ax.plot([line_x, line_x], [line_y0, line_y1], color="#c1121f", linewidth=2.8, linestyle="--", alpha=0.95)
        ax.text(
            line_x + 2.0,
            8.0,
            f"th={metric_threshold:.2f}\nleft: pure\nright: mix",
            color="#c1121f",
            fontsize=7.0,
            ha="left",
            va="top",
            bbox={"facecolor": (1.0, 1.0, 1.0, 0.88), "edgecolor": "#c1121f", "pad": 0.3},
        )
    ax.set_title(title)
    ax.set_axis_off()


def _save_combo_visual(
    display_img: np.ndarray,
    image_name: str,
    combo_token: str,
    label: str,
    patch_feats: Sequence[PatchFeature],
    selected_patch_ids: Sequence[int],
    metric_threshold: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(26.0, 8.5), dpi=180)
    _draw_patch_grid_on_ax(
        axes[0],
        img=display_img,
        patch_feats=patch_feats,
        selected_patch_ids=[],
        title=f"{image_name} | gt={label} | combo={combo_token} | sliding grid",
        highlight_selected=False,
    )
    _draw_sorted_patch_montage_on_ax(
        axes[1],
        img=display_img,
        patch_feats=patch_feats,
        metric_threshold=metric_threshold,
        title="Patches sorted by Q90(theta) (small -> large)",
    )
    h, w = display_img.shape[:2]
    pixel_mask = _pixel_coverage_mask(
        image_shape=(h, w),
        patch_bboxes=[feat.bbox for feat in patch_feats],
        selected_patch_indices=selected_patch_ids,
    )
    _draw_overlay_on_ax(
        axes[2],
        disp_img=display_img,
        pixel_mask=pixel_mask,
        title="Threshold-selected pure patches (semi-transparent red overlay)",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _analyze_single_image(
    array_path: Path,
    gt_label: str,
    cube_norm: np.ndarray,
    base_display_img: Optional[np.ndarray],
    combo: Tuple[int, int, int],
    metric_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    visual_dir: Path,
) -> Dict[str, object]:
    combo_idx = [ch - 1 for ch in combo]
    cube_3ch = cube_norm[..., combo_idx]
    patch_feats = _extract_patch_features(
        cube_3ch=cube_3ch,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    feature_result = _evaluate_feature(
        patch_feats=patch_feats,
        image_shape=cube_3ch.shape[:2],
        metric_threshold=metric_threshold,
    )
    display_img = base_display_img
    if display_img is None:
        display_img = _normalize_for_display(cube_3ch[..., :3])
    combo_token = _combo_token(combo)
    visual_path = visual_dir / f"{array_path.stem}__combo-{combo_token}.png"
    _save_combo_visual(
        display_img=display_img,
        image_name=array_path.name,
        combo_token=combo_token,
        label=gt_label,
        patch_feats=patch_feats,
        selected_patch_ids=feature_result["threshold_patch_ids"],
        metric_threshold=metric_threshold,
        out_path=visual_path,
    )
    metrics = np.asarray([feat.metric for feat in patch_feats], dtype=np.float64)
    return {
        "image_name": array_path.name,
        "image_path": str(array_path),
        "label": gt_label,
        "channel_combo": combo_token,
        "metric_threshold": float(metric_threshold),
        "visual_path": str(visual_path),
        "pred_label_stage1": "pure" if feature_result["threshold_patch_count"] > 0 else "mix",
        "threshold_patch_count": int(feature_result["threshold_patch_count"]),
        "total_patch_count": int(feature_result["total_patch_count"]),
        "pure_patch_ratio": float(feature_result["pure_patch_ratio"]),
        "pure_area_ratio": float(feature_result["pure_area_ratio"]),
        "metric_mean": float(metrics.mean()) if metrics.size > 0 else 0.0,
        "metric_median": float(np.median(metrics)) if metrics.size > 0 else 0.0,
        "metric_min": float(metrics.min()) if metrics.size > 0 else 0.0,
        "metric_max": float(metrics.max()) if metrics.size > 0 else 0.0,
        "threshold_patch_ids": feature_result["threshold_patch_ids"],
        "patch_metrics": metrics.tolist(),
    }


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    combos = [_parse_channel_combo(raw) for raw in args.channel_combos]
    combo_metric_thresholds = _parse_combo_metric_thresholds(
        raw_items=args.combo_metric_thresholds,
        combos=combos,
        default_threshold=args.metric_threshold,
    )
    excluded_filenames = _parse_bright_file_exclusions(args.exclude_bright_report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    visual_dir = args.output_dir / "visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)

    source_infos = []
    for input_path in args.input:
        array_paths = _collect_arrays(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
            excluded_filenames=excluded_filenames,
        )
        source_infos.append({"input_path": str(input_path), "array_paths": array_paths})

    all_array_paths = [p for info in source_infos for p in info["array_paths"]]
    label_map = _load_label_map(labels_csv=None, array_paths=all_array_paths)

    rows: List[Dict[str, object]] = []
    for array_path in all_array_paths:
        gt_label = label_map.get(array_path.name, "unknown")
        cube = np.load(array_path)
        if cube.ndim != 3 or cube.shape[2] < 9:
            continue
        cube_norm = _normalize_cube(cube)
        base_display_img = _load_display_image(array_path=array_path, jpg_dir=args.jpg_dir, target_hw=cube.shape[:2])
        for combo in combos:
            combo_token = _combo_token(combo)
            row = _analyze_single_image(
                array_path=array_path,
                gt_label=gt_label,
                cube_norm=cube_norm,
                base_display_img=base_display_img,
                combo=combo,
                metric_threshold=combo_metric_thresholds[combo_token],
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                visual_dir=visual_dir,
            )
            rows.append(row)

    csv_path = args.output_dir / "combo_rows.csv"
    json_path = args.output_dir / "combo_rows.json"
    fieldnames = [
        "image_name",
        "image_path",
        "label",
        "channel_combo",
        "metric_threshold",
        "visual_path",
        "pred_label_stage1",
        "threshold_patch_count",
        "total_patch_count",
        "pure_patch_ratio",
        "pure_area_ratio",
        "metric_mean",
        "metric_median",
        "metric_min",
        "metric_max",
        "threshold_patch_ids",
        "patch_metrics",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved visuals under: {visual_dir}")


if __name__ == "__main__":
    main()
