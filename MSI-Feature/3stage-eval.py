#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


DEFAULT_INPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/test-data-blf")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/3stage-eval-results")
DEFAULT_VIS_ROOT = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/vis")
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_Q_RATIO_VMIN = 1.0
DEFAULT_Q_RATIO_VMAX = 2.5


def _infer_label_from_name(name: str) -> Optional[str]:
    low = name.lower()
    if low.startswith("pure-") or low.startswith("pure_"):
        return "pure"
    if low.startswith("mix-") or low.startswith("mix_"):
        return "mix"
    return None


def _safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


def _collect_npy_files(
    path: Path,
    max_images: int = 0,
    random_sample: int = 0,
    sample_seed: int = 20260421,
    balance_all_mix: bool = False,
) -> List[Path]:
    files = sorted([p for p in path.rglob("*.npy") if p.is_file()])
    if balance_all_mix:
        mix_files = [p for p in files if _infer_label_from_name(p.name) == "mix"]
        pure_files = [p for p in files if _infer_label_from_name(p.name) == "pure"]
        if not mix_files:
            raise RuntimeError("No mix samples found for --balance_all_mix")
        if len(pure_files) < len(mix_files):
            raise RuntimeError(
                f"Not enough pure samples for --balance_all_mix: pure={len(pure_files)}, mix={len(mix_files)}"
            )
        rng = np.random.default_rng(sample_seed)
        pure_idx = np.sort(rng.choice(len(pure_files), size=len(mix_files), replace=False))
        pure_selected = [pure_files[int(idx)] for idx in pure_idx]
        files = sorted(mix_files + pure_selected)
    if random_sample > 0 and random_sample < len(files):
        rng = np.random.default_rng(sample_seed)
        indices = np.sort(rng.choice(len(files), size=random_sample, replace=False))
        files = [files[int(idx)] for idx in indices]
    if max_images > 0:
        files = files[:max_images]
    return files


def _read_msi_npy(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected [H, W, C] array, got {arr.shape} from {path}")
    return arr


def _sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def _patch_edges(length: int, patch_size: int) -> np.ndarray:
    if patch_size <= 0:
        raise ValueError("patch_size must be > 0")
    if patch_size >= length:
        return np.asarray([0, length], dtype=int)
    edges = list(range(0, length, patch_size))
    if edges[-1] != length:
        edges.append(length)
    return np.asarray(edges, dtype=int)


def _full_patch_starts(length: int, patch_size: int) -> np.ndarray:
    if patch_size <= 0:
        raise ValueError("patch_size must be > 0")
    if patch_size > length:
        return np.asarray([], dtype=int)
    return np.arange(0, length - patch_size + 1, patch_size, dtype=int)


def _patch_q_ratio(pixels: np.ndarray, eps: float = 1e-12) -> float:
    if pixels.shape[0] == 0:
        return 0.0
    pixels = pixels.astype(np.float64, copy=False)
    mean_vec = pixels.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0
    projections = pixels @ mean_vec / mean_norm
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


def _patch_spectral_l1_feature(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if pixels.shape[0] == 0:
        return np.zeros((pixels.shape[1],), dtype=np.float64)
    mean_vec = pixels.astype(np.float64, copy=False).mean(axis=0)
    total = float(mean_vec.sum())
    if abs(total) <= eps:
        return np.zeros_like(mean_vec, dtype=np.float64)
    return mean_vec / total


def _fit_pca_2d(features: np.ndarray) -> np.ndarray:
    if features.ndim != 2:
        raise ValueError(f"Expected [N, C] features, got {features.shape}")
    if features.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    centered = features - features.mean(axis=0, keepdims=True)
    if features.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]
    coords = centered @ components.T
    if coords.shape[1] == 1:
        coords = np.concatenate([coords, np.zeros((coords.shape[0], 1), dtype=coords.dtype)], axis=1)
    return coords[:, :2].astype(np.float64, copy=False)


def _extract_patch_metrics(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]]:
    h, w = img.shape[:2]
    ys = _sliding_positions(h, win_h, stride_h)
    xs = _sliding_positions(w, win_w, stride_w)

    q_ratios: List[float] = []
    spectral_features: List[np.ndarray] = []
    patch_bboxes: List[Tuple[int, int, int, int]] = []

    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = img[y0i:y1, x0i:x1, :]
            pixels = patch.reshape(-1, patch.shape[-1])
            q_ratios.append(_patch_q_ratio(pixels))
            spectral_features.append(_patch_spectral_l1_feature(pixels))
            patch_bboxes.append((x0i, y0i, x1, y1))

    spectral_features_arr = np.asarray(spectral_features, dtype=np.float64)
    pca_points = _fit_pca_2d(spectral_features_arr)
    return np.asarray(q_ratios, dtype=np.float64), pca_points, patch_bboxes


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
        idx = int(idx)
        if idx < 0 or idx >= len(patch_bboxes):
            continue
        x0, y0, x1, y1 = patch_bboxes[idx]
        pixel_mask[y0:y1, x0:x1] = True
    return pixel_mask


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


def split_into_patches(
    img: np.ndarray,
    patch_size: int,
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], Tuple[int, int]]:
    h, w = img.shape[:2]
    ys = _full_patch_starts(h, patch_size)
    xs = _full_patch_starts(w, patch_size)

    patches: List[np.ndarray] = []
    boxes: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = y0i + patch_size
            x1 = x0i + patch_size
            patches.append(img[y0i:y1, x0i:x1].copy())
            boxes.append((x0i, y0i, x1, y1))
    return patches, boxes, (len(ys), len(xs))


def shuffle_and_reassemble(img: np.ndarray, patch_size: int, seed: int) -> np.ndarray:
    patches, boxes, _ = split_into_patches(img, patch_size)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(patches))
    shuffled = img.copy()
    for dst_idx, src_idx in enumerate(permutation):
        x0, y0, x1, y1 = boxes[dst_idx]
        src_patch = patches[int(src_idx)]
        shuffled[y0:y1, x0:x1] = src_patch
    return shuffled


def _hist_range_for_image(img: np.ndarray) -> Tuple[float, float]:
    if np.issubdtype(img.dtype, np.integer):
        max_value = int(np.max(img)) if img.size else 0
        if max_value <= 16383:
            return 0.0, 16384.0
        dtype_max = float(np.iinfo(img.dtype).max)
        return 0.0, dtype_max + 1.0
    max_value = float(np.max(img)) if img.size else 1.0
    if max_value <= 1.5:
        return 0.0, 1.0
    return 0.0, max_value


def compute_patch_histograms(img: np.ndarray, patch_size: int, bins: int) -> np.ndarray:
    patches, _, _ = split_into_patches(img, patch_size)
    patch_hists: List[np.ndarray] = []
    hist_min, hist_max = _hist_range_for_image(img)

    for patch in patches:
        hist_parts: List[np.ndarray] = []
        for ch in range(patch.shape[2]):
            hist, _ = np.histogram(patch[..., ch].reshape(-1), bins=bins, range=(hist_min, hist_max))
            hist_parts.append(hist.astype(np.float64))
        patch_hist = np.concatenate(hist_parts, axis=0)
        total = float(patch_hist.sum())
        if total > 0.0:
            patch_hist /= total
        patch_hists.append(patch_hist)

    return np.stack(patch_hists, axis=0)


def bhattacharyya_matrices(histograms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sqrt_hist = np.sqrt(np.clip(histograms, 0.0, None))
    bc = sqrt_hist @ sqrt_hist.T
    bc = np.clip(bc, 1e-12, 1.0)
    bd = -np.log(bc)
    return bc, bd


def _seed_from_name(name: str, base_seed: int) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return (base_seed + offset) % (2**32)


def _compute_bd_mean(
    img: np.ndarray,
    image_name: str,
    shuffle_patch_size: int,
    analysis_patch_size: int,
    bins: int,
    base_seed: int,
) -> float:
    seed = _seed_from_name(Path(image_name).stem, base_seed)
    shuffled_img = shuffle_and_reassemble(img, patch_size=shuffle_patch_size, seed=seed)
    patch_hists = compute_patch_histograms(shuffled_img, patch_size=analysis_patch_size, bins=bins)
    if patch_hists.shape[0] < 2:
        return 0.0
    bc, _ = bhattacharyya_matrices(patch_hists)
    iu = np.triu_indices(bc.shape[0], k=1)
    coeffs = bc[iu]
    if coeffs.size == 0:
        return 0.0
    return float((-np.log(coeffs)).mean())


def _confusion_counts(rows: Sequence[Dict[str, object]], pred_key: str) -> Dict[str, int]:
    tp = sum(1 for row in rows if row["gt_label"] == "mix" and row[pred_key] == "mix")
    tn = sum(1 for row in rows if row["gt_label"] == "pure" and row[pred_key] == "pure")
    fp = sum(1 for row in rows if row["gt_label"] == "pure" and row[pred_key] == "mix")
    fn = sum(1 for row in rows if row["gt_label"] == "mix" and row[pred_key] == "pure")
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _summary(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    pred_key = "pred_label_final"
    total = len(rows)
    correct = sum(int(row["is_correct_final"]) for row in rows)
    pure_total = sum(1 for row in rows if row["gt_label"] == "pure")
    mix_total = sum(1 for row in rows if row["gt_label"] == "mix")
    pure_correct = sum(1 for row in rows if row["gt_label"] == "pure" and row[pred_key] == "pure")
    mix_correct = sum(1 for row in rows if row["gt_label"] == "mix" and row[pred_key] == "mix")
    confusion = _confusion_counts(rows, pred_key=pred_key)
    mix_precision = _safe_div(confusion["tp"], confusion["tp"] + confusion["fp"])
    mix_recall = _safe_div(confusion["tp"], confusion["tp"] + confusion["fn"])
    mix_f1 = _safe_div(2.0 * mix_precision * mix_recall, mix_precision + mix_recall)

    return {
        "total_images": int(total),
        "accuracy_all": _safe_div(correct, total),
        "accuracy_pure": _safe_div(pure_correct, pure_total),
        "accuracy_mix": _safe_div(mix_correct, mix_total),
        "mix_precision": mix_precision,
        "mix_recall": mix_recall,
        "mix_f1": mix_f1,
        "stage1_mix_count": int(sum(1 for row in rows if row["pred_label_stage1"] == "mix")),
        "hist_applied_count": int(sum(1 for row in rows if row["hist_applied"])),
        "hist_flipped_to_pure_count": int(sum(1 for row in rows if row["hist_flipped"])),
        "confusion_matrix": {
            "labels": ["pure", "mix"],
            "rows_gt_cols_pred": [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]],
            "pure_as_pure": confusion["tn"],
            "pure_as_mix": confusion["fp"],
            "mix_as_pure": confusion["fn"],
            "mix_as_mix": confusion["tp"],
        },
    }


def _write_csv(rows: Sequence[Dict[str, object]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = [
        "image_name",
        "image_path",
        "gt_label",
        "pred_label_stage1",
        "pred_label_final",
        "is_correct_final",
        "hist_applied",
        "hist_flipped",
        "pure_area_ratio",
        "pure_patch_ratio",
        "clustered_patch_ratio",
        "threshold_patch_count",
        "clustered_patch_count",
        "total_patch_count",
        "bd_mean",
        "q_ratio_mean",
        "q_ratio_median",
        "q_ratio_min",
        "q_ratio_max",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _format_param_token(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def _scatter_run_dir(args: argparse.Namespace) -> Path:
    parts = [
        f"metric-{_format_param_token(args.metric_threshold)}",
        f"area-{_format_param_token(args.image_pure_area_threshold)}",
        f"eps-{_format_param_token(args.pca_dbscan_eps)}",
        f"mins-{args.dbscan_min_samples}",
        f"hbd-{_format_param_token(args.hist_bd_threshold)}",
        f"win-{args.win_h}x{args.win_w}",
        f"stride-{args.stride_h}x{args.stride_w}",
    ]
    if args.balance_all_mix:
        parts.append("balance-all-mix")
    return DEFAULT_VIS_ROOT / "__".join(parts)


def _jpg_name_from_npy_name(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("mix-"):
        stem = stem[4:]
    elif stem.startswith("pure-"):
        stem = stem[5:]
    base = stem.split("_", 1)[0]
    return f"{base}.jpg"


def _load_reference_jpg(npy_name: str, target_hw: Sequence[int]) -> Optional[np.ndarray]:
    jpg_path = DEFAULT_JPG_DIR / _jpg_name_from_npy_name(npy_name)
    if not jpg_path.exists():
        return None
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    with Image.open(jpg_path) as im:
        rgb = im.convert("RGB")
        rgb = rgb.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        return np.asarray(rgb)


def _rasterize_patch_values(
    image_shape: Sequence[int],
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    values: np.ndarray,
) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    acc = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.float64)
    for idx, (x0, y0, x1, y1) in enumerate(patch_bboxes):
        v = float(values[idx]) if idx < len(values) else 0.0
        acc[y0:y1, x0:x1] += v
        cnt[y0:y1, x0:x1] += 1.0
    out = np.zeros((h, w), dtype=np.float64)
    valid = cnt > 0
    out[valid] = acc[valid] / cnt[valid]
    return out


def _save_case_visual(
    image_name: str,
    gt_label: str,
    all_points: np.ndarray,
    feature_result: Dict[str, object],
    row: Dict[str, object],
    q_ratios: np.ndarray,
    patch_bboxes: Sequence[Tuple[int, int, int, int]],
    image_shape: Sequence[int],
    display_img: Optional[np.ndarray],
    q_ratio_vmin: float,
    q_ratio_vmax: float,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    threshold_points = np.asarray(feature_result["threshold_points"], dtype=np.float64)
    largest_cluster_local_idx = list(feature_result["largest_cluster_local_idx"])
    pure_pixel_mask = np.asarray(feature_result["pure_pixel_mask"], dtype=bool)
    q_ratio_map = _rasterize_patch_values(image_shape=image_shape, patch_bboxes=patch_bboxes, values=q_ratios)

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 10.5), dpi=180)
    ax = axes[0, 0]
    if display_img is not None:
        ax.imshow(display_img)
        ax.set_title("Reference JPG resized to MSI resolution")
        ax.set_axis_off()
    else:
        ax.imshow(np.zeros((int(image_shape[0]), int(image_shape[1]), 3), dtype=np.uint8))
        ax.set_title("Reference JPG not found")
        ax.set_axis_off()

    ax = axes[0, 1]
    if all_points.size > 0:
        ax.scatter(
            all_points[:, 0],
            all_points[:, 1],
            s=12,
            c="#d9d9d9",
            linewidths=0.0,
            alpha=0.55,
            label="all patches",
        )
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
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Stage2 PCA Scatter")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
    ax.legend(loc="best", fontsize=8)

    ax = axes[0, 2]
    im1 = ax.imshow(q_ratio_map, cmap="viridis", vmin=q_ratio_vmin, vmax=q_ratio_vmax)
    ax.set_title("Stage1 Q-ratio Heatmap")
    ax.set_axis_off()
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 0]
    if display_img is not None:
        ax.imshow(display_img)
        if pure_pixel_mask.any():
            overlay = np.zeros((pure_pixel_mask.shape[0], pure_pixel_mask.shape[1], 4), dtype=np.float32)
            overlay[pure_pixel_mask, 0] = 1.0
            overlay[pure_pixel_mask, 3] = 0.30
            ax.imshow(overlay)
        ax.set_title(f"DBSCAN Selected Area | ratio={float(row['pure_area_ratio']):.4f}")
    else:
        ax.imshow(pure_pixel_mask.astype(np.float32), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"DBSCAN Selected Area | ratio={float(row['pure_area_ratio']):.4f}")
    ax.set_axis_off()

    info_lines = [
        f"image: {image_name}",
        f"gt: {gt_label}",
        f"stage1_pred: {row['pred_label_stage1']}",
        f"final_pred: {row['pred_label_final']}",
        f"is_correct: {int(row['is_correct_final'])}",
        "",
        f"metric_threshold: {float(row['metric_threshold']):.4f}",
        f"pca_dbscan_eps: {float(row['pca_dbscan_eps']):.6f}",
        f"dbscan_min_samples: {int(row['dbscan_min_samples'])}",
        f"image_pure_area_threshold: {float(row['image_pure_area_threshold']):.4f}",
        f"hist_bd_threshold: {float(row['hist_bd_threshold']):.4f}",
        f"hist_applied: {bool(row['hist_applied'])}",
        f"hist_flipped: {bool(row['hist_flipped'])}",
        f"bd_mean: {float(row['bd_mean']):.4f}",
        "",
        f"pure_area_ratio: {float(row['pure_area_ratio']):.4f}",
        f"pure_patch_ratio: {float(row['pure_patch_ratio']):.4f}",
        f"clustered_patch_ratio: {float(row['clustered_patch_ratio']):.4f}",
        f"threshold_patch_count: {int(row['threshold_patch_count'])}",
        f"clustered_patch_count: {int(row['clustered_patch_count'])}",
        f"total_patch_count: {int(row['total_patch_count'])}",
        "",
        f"q_ratio_mean: {float(row['q_ratio_mean']):.4f}",
        f"q_ratio_median: {float(row['q_ratio_median']):.4f}",
        f"q_ratio_min: {float(row['q_ratio_min']):.4f}",
        f"q_ratio_max: {float(row['q_ratio_max']):.4f}",
    ]
    axes[1, 1].axis("off")
    axes[1, 1].text(0.0, 1.0, "\n".join(info_lines), va="top", ha="left", fontsize=10, family="monospace")
    axes[1, 1].set_title("Case Info")
    axes[1, 2].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _save_case_json(
    image_name: str,
    image_path: str,
    gt_label: str,
    row: Dict[str, object],
    out_path: Path,
) -> None:
    payload = {
        "image_name": image_name,
        "image_path": image_path,
        "gt_label": gt_label,
        "pred_label_stage1": row["pred_label_stage1"],
        "pred_label_final": row["pred_label_final"],
        "is_correct_final": row["is_correct_final"],
        "hist_applied": row["hist_applied"],
        "hist_flipped": row["hist_flipped"],
        "metric_threshold": row["metric_threshold"],
        "image_pure_area_threshold": row["image_pure_area_threshold"],
        "pca_dbscan_eps": row["pca_dbscan_eps"],
        "dbscan_min_samples": row["dbscan_min_samples"],
        "hist_bd_threshold": row["hist_bd_threshold"],
        "bd_mean": row["bd_mean"],
        "pure_area_ratio": row["pure_area_ratio"],
        "pure_patch_ratio": row["pure_patch_ratio"],
        "clustered_patch_ratio": row["clustered_patch_ratio"],
        "threshold_patch_count": row["threshold_patch_count"],
        "clustered_patch_count": row["clustered_patch_count"],
        "total_patch_count": row["total_patch_count"],
        "q_ratio_mean": row["q_ratio_mean"],
        "q_ratio_median": row["q_ratio_median"],
        "q_ratio_min": row["q_ratio_min"],
        "q_ratio_max": row["q_ratio_max"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _process_single_image(
    image_path: Path,
    gt_label: str,
    metric_threshold: float,
    image_pure_area_threshold: float,
    pca_dbscan_eps: float,
    dbscan_min_samples: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    hist_bd_threshold: float,
    shuffle_patch_size: int,
    analysis_patch_size: int,
    hist_bins: int,
    hist_seed: int,
    export_scatter: bool,
    scatter_output_roots: Dict[str, Path],
    q_ratio_vmin: float,
    q_ratio_vmax: float,
) -> Dict[str, object]:
    img = _read_msi_npy(image_path)
    q_ratios, pca_points, patch_bboxes = _extract_patch_metrics(
        img=img,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )

    feature_result = _evaluate_feature(
        points=pca_points,
        q_ratios=q_ratios,
        patch_bboxes=patch_bboxes,
        image_shape=img.shape[:2],
        metric_threshold=metric_threshold,
        dbscan_eps=pca_dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        image_pure_area_threshold=image_pure_area_threshold,
    )

    bd_mean = _compute_bd_mean(
        img=img,
        image_name=image_path.name,
        shuffle_patch_size=shuffle_patch_size,
        analysis_patch_size=analysis_patch_size,
        bins=hist_bins,
        base_seed=hist_seed,
    )

    q_ratio_summary = {
        "mean": float(q_ratios.mean()) if q_ratios.size > 0 else 0.0,
        "median": float(np.median(q_ratios)) if q_ratios.size > 0 else 0.0,
        "min": float(q_ratios.min()) if q_ratios.size > 0 else 0.0,
        "max": float(q_ratios.max()) if q_ratios.size > 0 else 0.0,
    }

    stage1_pred = str(feature_result["pred_label"])
    hist_applied = stage1_pred == "mix"
    hist_flipped = hist_applied and bd_mean < hist_bd_threshold
    final_pred = "pure" if hist_flipped else stage1_pred
    is_correct = int(final_pred == gt_label)

    row = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "gt_label": gt_label,
        "pred_label_stage1": stage1_pred,
        "pred_label_final": final_pred,
        "is_correct_final": is_correct,
        "hist_applied": hist_applied,
        "hist_flipped": hist_flipped,
        "metric_threshold": float(metric_threshold),
        "image_pure_area_threshold": float(image_pure_area_threshold),
        "pca_dbscan_eps": float(pca_dbscan_eps),
        "dbscan_min_samples": int(dbscan_min_samples),
        "hist_bd_threshold": float(hist_bd_threshold),
        "hist_shuffle_patch_size": int(shuffle_patch_size),
        "hist_analysis_patch_size": int(analysis_patch_size),
        "hist_bins": int(hist_bins),
        "hist_seed": int(hist_seed),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "bd_mean": float(bd_mean),
        "pure_area_ratio": float(feature_result["pure_area_ratio"]),
        "pure_patch_ratio": float(feature_result["pure_patch_ratio"]),
        "clustered_patch_ratio": float(feature_result["clustered_patch_ratio"]),
        "threshold_patch_count": int(feature_result["threshold_patch_count"]),
        "clustered_patch_count": int(feature_result["clustered_patch_count"]),
        "total_patch_count": int(feature_result["total_patch_count"]),
        "q_ratio_mean": q_ratio_summary["mean"],
        "q_ratio_median": q_ratio_summary["median"],
        "q_ratio_min": q_ratio_summary["min"],
        "q_ratio_max": q_ratio_summary["max"],
    }

    if export_scatter:
        stem = Path(image_path.name).stem
        if hist_flipped:
            scatter_dir = (
                scatter_output_roots["hist_flipped_correct"]
                if is_correct
                else scatter_output_roots["hist_flipped_wrong"]
            )
        else:
            scatter_dir = scatter_output_roots["success_cases"] if is_correct else scatter_output_roots["failure_cases"]
        display_img = _load_reference_jpg(image_path.name, target_hw=img.shape[:2])
        _save_case_visual(
            image_name=image_path.name,
            gt_label=gt_label,
            all_points=pca_points,
            feature_result=feature_result,
            row=row,
            q_ratios=q_ratios,
            patch_bboxes=patch_bboxes,
            image_shape=img.shape[:2],
            display_img=display_img,
            q_ratio_vmin=q_ratio_vmin,
            q_ratio_vmax=q_ratio_vmax,
            out_path=scatter_dir / f"{stem}.png",
        )
        _save_case_json(
            image_name=image_path.name,
            image_path=str(image_path),
            gt_label=gt_label,
            row=row,
            out_path=scatter_dir / f"{stem}.json",
        )

    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="3-stage pure-vs-mix evaluation for 9-channel MSI .npy inputs.")
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metric_threshold", type=float, default=1.2)
    parser.add_argument("--image_pure_area_threshold", type=float, default=0.60)
    parser.add_argument("--pca_dbscan_eps", type=float, default=0.02)
    parser.add_argument("--dbscan_min_samples", type=int, default=2)
    parser.add_argument("--hist_bd_threshold", type=float, default=0.11)
    parser.add_argument("--hist_shuffle_patch_size", type=int, default=8)
    parser.add_argument("--hist_analysis_patch_size", type=int, default=16)
    parser.add_argument("--hist_bins", type=int, default=32)
    parser.add_argument("--hist_seed", type=int, default=20260420)
    parser.add_argument("--win_h", type=int, default=16)
    parser.add_argument("--win_w", type=int, default=16)
    parser.add_argument("--stride_h", type=int, default=8)
    parser.add_argument("--stride_w", type=int, default=8)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--random_sample", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=20260421)
    parser.add_argument(
        "--balance_all_mix",
        action="store_true",
        help="Use all mix samples and randomly sample the same number of pure samples.",
    )
    parser.add_argument(
        "--export_scatter",
        action="store_true",
        help="Export per-image PCA 2D scatter plots for Stage2 inspection.",
    )
    parser.add_argument("--q_ratio_vmin", type=float, default=DEFAULT_Q_RATIO_VMIN)
    parser.add_argument("--q_ratio_vmax", type=float, default=DEFAULT_Q_RATIO_VMAX)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"--input_dir not found: {args.input_dir}")

    image_paths = _collect_npy_files(
        path=args.input_dir,
        max_images=args.max_images,
        random_sample=args.random_sample,
        sample_seed=args.sample_seed,
        balance_all_mix=args.balance_all_mix,
    )
    if not image_paths:
        raise RuntimeError(f"No .npy files found under {args.input_dir}")

    scatter_base_dir = _scatter_run_dir(args)
    scatter_output_roots = {
        "success_cases": scatter_base_dir / "success_cases",
        "failure_cases": scatter_base_dir / "failure_cases",
        "hist_flipped_correct": scatter_base_dir / "hist_flipped_correct",
        "hist_flipped_wrong": scatter_base_dir / "hist_flipped_wrong",
    }

    rows: List[Dict[str, object]] = []
    iterator = image_paths
    if tqdm is not None:
        iterator = tqdm(image_paths, desc="Evaluating", unit="img")

    for idx, image_path in enumerate(iterator, start=1):
        gt_label = _infer_label_from_name(image_path.name)
        if gt_label is None:
            raise RuntimeError(f"Cannot infer label from filename: {image_path.name}")
        rows.append(
            _process_single_image(
                image_path=image_path,
                gt_label=gt_label,
                metric_threshold=args.metric_threshold,
                image_pure_area_threshold=args.image_pure_area_threshold,
                pca_dbscan_eps=args.pca_dbscan_eps,
                dbscan_min_samples=args.dbscan_min_samples,
                win_h=args.win_h,
                win_w=args.win_w,
                stride_h=args.stride_h,
                stride_w=args.stride_w,
                hist_bd_threshold=args.hist_bd_threshold,
                shuffle_patch_size=args.hist_shuffle_patch_size,
                analysis_patch_size=args.hist_analysis_patch_size,
                hist_bins=args.hist_bins,
                hist_seed=args.hist_seed,
                export_scatter=args.export_scatter,
                scatter_output_roots=scatter_output_roots,
                q_ratio_vmin=args.q_ratio_vmin,
                q_ratio_vmax=args.q_ratio_vmax,
            )
        )
        if tqdm is None and (idx % 25 == 0 or idx == len(image_paths)):
            print(f"processed {idx}/{len(image_paths)}")

    summary = _summary(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, args.output_dir / "per_image_results.csv")
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "input_dir": str(args.input_dir),
                "output_dir": str(args.output_dir),
                "params": {
                    "metric_threshold": args.metric_threshold,
                    "image_pure_area_threshold": args.image_pure_area_threshold,
                    "pca_dbscan_eps": args.pca_dbscan_eps,
                    "dbscan_min_samples": args.dbscan_min_samples,
                    "hist_bd_threshold": args.hist_bd_threshold,
                    "hist_shuffle_patch_size": args.hist_shuffle_patch_size,
                    "hist_analysis_patch_size": args.hist_analysis_patch_size,
                    "hist_bins": args.hist_bins,
                    "hist_seed": args.hist_seed,
                    "win_h": args.win_h,
                    "win_w": args.win_w,
                    "stride_h": args.stride_h,
                    "stride_w": args.stride_w,
                    "balance_all_mix": args.balance_all_mix,
                    "sample_seed": args.sample_seed,
                    "export_scatter": args.export_scatter,
                    "q_ratio_vmin": args.q_ratio_vmin,
                    "q_ratio_vmax": args.q_ratio_vmax,
                },
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
