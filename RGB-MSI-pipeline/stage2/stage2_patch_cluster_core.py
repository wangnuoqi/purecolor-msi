#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ComboSpec:
    combo: Tuple[int, int, int]
    stage1_threshold: float
    combo_token: str = ""

    def __post_init__(self) -> None:
        token = self.combo_token or "".join(str(int(ch)) for ch in self.combo)
        object.__setattr__(self, "combo_token", token)


@dataclass(frozen=True)
class Stage1Config:
    win_h: int = 48
    win_w: int = 48
    stride_h: int = 24
    stride_w: int = 24


@dataclass(frozen=True)
class Stage2Config:
    dbscan_eps: float = 0.0045
    dbscan_min_samples: int = 2
    image_pure_area_threshold: float = 0.60
    coord_mode: str = "sum_ratio"


@dataclass(frozen=True)
class PatchFeature:
    patch_id: int
    bbox: Tuple[int, int, int, int]
    metric: float
    coord: np.ndarray


@dataclass
class Stage1Result:
    combo_token: str
    combo: Tuple[int, int, int]
    metric_threshold: float
    patch_bboxes: List[Tuple[int, int, int, int]]
    patch_features: List[PatchFeature]
    metrics: np.ndarray
    selected_patch_ids: List[int]


@dataclass
class Stage2Result:
    combo_token: str
    threshold_patch_ids: List[int]
    clustered_patch_ids: List[int]
    pure_pixel_mask: np.ndarray
    pure_patch_ratio: float
    clustered_patch_ratio: float
    pure_area_ratio: float
    pred_label: str
    cluster_labels: np.ndarray = field(repr=False)


def combo_token(combo: Sequence[int]) -> str:
    return "".join(str(int(ch)) for ch in combo)


def parse_channel_combo(raw: str) -> Tuple[int, int, int]:
    token = str(raw).strip().replace(",", "").replace("-", "").replace("_", "")
    if len(token) != 3 or any(ch < "1" or ch > "9" for ch in token):
        raise ValueError(f"Invalid channel combo: {raw}. Use forms like 147 or 1,4,7")
    values = tuple(int(ch) for ch in token)
    if len(set(values)) != 3:
        raise ValueError(f"Channel combo must contain 3 distinct channels: {raw}")
    return values


def sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def normalize_cube(cube: np.ndarray) -> np.ndarray:
    arr = cube.astype(np.float32, copy=False)
    if np.issubdtype(cube.dtype, np.integer):
        scale = 16383.0 if cube.dtype == np.uint16 else float(np.iinfo(cube.dtype).max)
    else:
        scale = float(np.nanmax(arr)) if arr.size else 1.0
        scale = 1.0 if scale <= 1.5 else scale
    if scale <= 0:
        scale = 1.0
    return arr / scale


def l2_normalize_pixels(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    data = pixels.astype(np.float64, copy=False)
    denom = np.linalg.norm(data, axis=1, keepdims=True)
    safe = np.where(denom > eps, denom, 1.0)
    out = data / safe
    out[denom[:, 0] <= eps] = 0.0
    return out


def q90_theta_metric(pixels: np.ndarray, eps: float = 1e-12) -> float:
    if pixels.shape[0] == 0:
        return 0.0
    chroma = l2_normalize_pixels(pixels, eps=eps)
    mean_vec = chroma.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 180.0
    mean_dir = mean_vec / mean_norm
    cosines = np.clip(chroma @ mean_dir, -1.0, 1.0)
    theta = np.degrees(np.arccos(cosines))
    return float(np.percentile(theta, 90.0))


def patch_coord_sum_ratio(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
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


def patch_coord_l2_sum_ratio(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    chroma = l2_normalize_pixels(pixels, eps=eps)
    return patch_coord_sum_ratio(chroma, eps=eps)


def patch_coord_l2_mean(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    chroma = l2_normalize_pixels(pixels, eps=eps)
    mean_vec = chroma.mean(axis=0)
    return mean_vec[:2].astype(np.float64, copy=True)


def patch_selected_coord(pixels: np.ndarray, coord_mode: str = "sum_ratio") -> np.ndarray:
    if coord_mode == "sum_ratio":
        return patch_coord_sum_ratio(pixels)
    if coord_mode == "l2_sum_ratio":
        return patch_coord_l2_sum_ratio(pixels)
    if coord_mode == "l2_mean":
        return patch_coord_l2_mean(pixels)
    raise ValueError(f"Unsupported coord_mode: {coord_mode}")


def extract_patch_features(
    cube_3ch: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    coord_mode: str = "sum_ratio",
) -> List[PatchFeature]:
    h, w = cube_3ch.shape[:2]
    ys = sliding_positions(h, win_h, stride_h)
    xs = sliding_positions(w, win_w, stride_w)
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
                    metric=q90_theta_metric(pixels),
                    coord=patch_selected_coord(pixels, coord_mode=coord_mode),
                )
            )
            patch_id += 1
    return feats


def selected_patch_ids_for_threshold(metrics: np.ndarray, metric_threshold: float) -> np.ndarray:
    return np.where(metrics < metric_threshold)[0]


def dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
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


def largest_cluster_indices(labels: np.ndarray) -> np.ndarray:
    valid = labels[labels >= 0]
    if valid.size == 0:
        return np.empty((0,), dtype=int)
    largest_label = np.bincount(valid).argmax()
    return np.where(labels == largest_label)[0]


def pixel_coverage_mask(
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


def safe_div(a: float, b: float) -> float:
    if b <= 0:
        return 0.0
    return float(a / b)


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
