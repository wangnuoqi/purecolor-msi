#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage2/.runtime-cache")
try:
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    import imageio as iio


THIS_DIR = Path(__file__).resolve().parent
STAGE1_DIR = THIS_DIR.parent / "stage1"
L2_MODULE_PATH = STAGE1_DIR / "stage1_q90theta_patch_core.py"
DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/data/purecolor_new_blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/data/mixcolor_new_blf")
DEFAULT_STAGE1_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage1/results/stage1_rgb_png_threshold_search/stage1_qtheta90_threshold_search_results.json"
)
DEFAULT_OUTPUT_DIR = THIS_DIR / "results" / "stage2_rgbcoord_png_search"


def load_l2_module():
    spec = importlib.util.spec_from_file_location("stage1_q90theta_patch_core", L2_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_rgb_image(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected RGB-like image, got shape {img.shape} from {path}")
    if img.shape[-1] > 3:
        img = img[..., :3]
    return img


def patch_rgb_ratio_coord(pixels_rgb: np.ndarray) -> np.ndarray:
    if pixels_rgb.shape[0] == 0:
        return np.zeros((2,), dtype=np.float64)
    pixels = pixels_rgb.astype(np.float64, copy=False)
    denom = pixels.sum(axis=1, keepdims=True)
    safe = np.where(denom > 0.0, denom, 1.0)
    feat = np.empty((pixels.shape[0], 2), dtype=np.float64)
    feat[:, 0] = pixels[:, 0] / safe[:, 0]
    feat[:, 1] = pixels[:, 1] / safe[:, 0]
    feat[denom[:, 0] <= 0.0] = 0.0
    return feat.mean(axis=0)


def sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def extract_patch_metrics(
    mod,
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]]:
    h, w = img.shape[:2]
    ys = sliding_positions(h, win_h, stride_h)
    xs = sliding_positions(w, win_w, stride_w)

    q_ratios: List[float] = []
    rgb_ratio_points: List[np.ndarray] = []
    patch_bboxes: List[Tuple[int, int, int, int]] = []

    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = img[y0i:y1, x0i:x1, :3]
            patch_norm = mod._normalize_cube(patch)
            patch_feats = mod._extract_patch_features(
                cube_3ch=patch_norm,
                win_h=patch.shape[0],
                win_w=patch.shape[1],
                stride_h=patch.shape[0],
                stride_w=patch.shape[1],
            )
            metric = float(patch_feats[0].metric) if patch_feats else 0.0
            pixels = patch.reshape(-1, 3)
            q_ratios.append(metric)
            rgb_ratio_points.append(patch_rgb_ratio_coord(pixels))
            patch_bboxes.append((x0i, y0i, x1, y1))

    return (
        np.asarray(q_ratios, dtype=np.float64),
        np.asarray(rgb_ratio_points, dtype=np.float64),
        patch_bboxes,
    )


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
    counts = np.bincount(valid)
    largest_label = int(np.argmax(counts))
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


def summarize_area_gap(pure_ratios: np.ndarray, mix_ratios: np.ndarray) -> Dict[str, float]:
    pure = np.asarray(pure_ratios, dtype=np.float64).reshape(-1)
    mix = np.asarray(mix_ratios, dtype=np.float64).reshape(-1)
    if pure.size == 0 or mix.size == 0:
        raise ValueError("pure_ratios and mix_ratios must both be non-empty")
    pure_mean = float(pure.mean())
    mix_mean = float(mix.mean())
    return {
        "pure_area_ratio_mean": pure_mean,
        "mix_area_ratio_mean": mix_mean,
        "pure_area_ratio_median": float(np.median(pure)),
        "mix_area_ratio_median": float(np.median(mix)),
        "score": pure_mean - mix_mean,
    }


def build_image_cache(
    mod,
    image_paths: Sequence[Path],
    metric_threshold: float,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> List[Dict[str, object]]:
    cache: List[Dict[str, object]] = []
    total = len(image_paths)
    for idx, image_path in enumerate(image_paths, start=1):
        img = read_rgb_image(image_path)
        q_ratios, rgb_points, patch_bboxes = extract_patch_metrics(
            mod=mod,
            img=img,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        threshold_idx = np.where(q_ratios <= metric_threshold)[0]
        threshold_points = rgb_points[threshold_idx] if threshold_idx.size > 0 else np.zeros((0, 2), dtype=np.float64)
        cache.append(
            {
                "image_name": image_path.name,
                "image_shape": img.shape[:2],
                "patch_bboxes": patch_bboxes,
                "threshold_idx": threshold_idx,
                "threshold_points": threshold_points,
            }
        )
        if idx % 10 == 0 or idx == total:
            print(f"[cache] prepared {idx}/{total} images", flush=True)
    return cache


def evaluate_cached_image(cached: Dict[str, object], dbscan_eps: float, dbscan_min_samples: int) -> float:
    threshold_idx = np.asarray(cached["threshold_idx"], dtype=int)
    threshold_points = np.asarray(cached["threshold_points"], dtype=np.float64)
    cluster_labels = dbscan_labels(threshold_points, eps=dbscan_eps, min_samples=dbscan_min_samples)
    largest_local_idx = largest_cluster_indices(cluster_labels)
    clustered_patch_idx = threshold_idx[largest_local_idx] if largest_local_idx.size > 0 else np.empty((0,), dtype=int)
    pure_pixel_mask = pixel_coverage_mask(cached["image_shape"], cached["patch_bboxes"], clustered_patch_idx.tolist())
    pure_area = float(np.sum(pure_pixel_mask))
    total_area = float(int(cached["image_shape"][0]) * int(cached["image_shape"][1]))
    return pure_area / total_area if total_area > 0 else 0.0


def print_progress(current: int, total: int, eps: float, min_samples: int, score: float) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * current / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * current / total_safe
    end = "\n" if current >= total else "\r"
    print(
        f"[stage2] [{bar}] {current}/{total} ({percent:5.1f}%) "
        f"eps={eps:.3f} min_samples={min_samples} score={score:.6f}",
        end=end,
        flush=True,
    )


def search_stage2(
    pure_cache: Sequence[Dict[str, object]],
    mix_cache: Sequence[Dict[str, object]],
    metric_threshold: float,
    eps_values: Sequence[float],
    min_samples_values: Sequence[int],
) -> tuple[List[Dict[str, float]], Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    best_row: Dict[str, float] | None = None
    total_jobs = len(eps_values) * len(min_samples_values)
    job_idx = 0

    for eps in eps_values:
        for min_samples in min_samples_values:
            job_idx += 1
            pure_arr = np.asarray([evaluate_cached_image(cached, eps, min_samples) for cached in pure_cache], dtype=np.float64)
            mix_arr = np.asarray([evaluate_cached_image(cached, eps, min_samples) for cached in mix_cache], dtype=np.float64)
            summary = summarize_area_gap(pure_arr, mix_arr)
            row: Dict[str, float] = {
                "dbscan_eps": float(eps),
                "dbscan_min_samples": int(min_samples),
                "metric_threshold": float(metric_threshold),
                "score": float(summary["score"]),
                "pure_area_ratio_mean": float(summary["pure_area_ratio_mean"]),
                "mix_area_ratio_mean": float(summary["mix_area_ratio_mean"]),
                "pure_area_ratio_median": float(summary["pure_area_ratio_median"]),
                "mix_area_ratio_median": float(summary["mix_area_ratio_median"]),
            }
            rows.append(row)
            if best_row is None or row["score"] > best_row["score"]:
                best_row = row
            print_progress(job_idx, total_jobs, float(eps), int(min_samples), float(row["score"]))

    assert best_row is not None
    return rows, best_row


def write_results_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dbscan_eps",
        "dbscan_min_samples",
        "metric_threshold",
        "score",
        "pure_area_ratio_mean",
        "mix_area_ratio_mean",
        "pure_area_ratio_median",
        "mix_area_ratio_median",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    eps_values = sorted({float(row["dbscan_eps"]) for row in rows})
    ms_values = sorted({int(row["dbscan_min_samples"]) for row in rows})
    grid = np.zeros((len(ms_values), len(eps_values)), dtype=np.float64)
    eps_to_idx = {v: i for i, v in enumerate(eps_values)}
    ms_to_idx = {v: i for i, v in enumerate(ms_values)}
    for row in rows:
        grid[ms_to_idx[int(row["dbscan_min_samples"])], eps_to_idx[float(row["dbscan_eps"])]] = float(row["score"])

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=180)
    im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(eps_values)))
    ax.set_xticklabels([f"{v:.3f}" for v in eps_values], rotation=45, ha="right")
    ax.set_yticks(range(len(ms_values)))
    ax.set_yticklabels([str(v) for v in ms_values])
    ax.set_xlabel("DBSCAN eps")
    ax.set_ylabel("DBSCAN min_samples")
    ax.set_title("Stage2 RGB Coord Grid Search Score")
    fig.colorbar(im, ax=ax, label="score = pure_mean_area - mix_mean_area")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def resolve_paths(root: Path, names: Sequence[str]) -> List[Path]:
    paths = [root / name for name in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} selected images. Examples: {missing[:10]}")
    return paths


def run_stage2_search(
    pure_dir: Path,
    mix_dir: Path,
    stage1_json: Path,
    output_dir: Path,
    eps_min: float,
    eps_max: float,
    eps_step: float,
    min_samples_min: int,
    min_samples_max: int,
    min_samples_step: int,
) -> Path:
    stage1_payload = json.loads(stage1_json.read_text(encoding="utf-8"))
    if "threshold_search" in stage1_payload:
        metric_threshold = float(stage1_payload["threshold_search"]["best_threshold"]["threshold"])
    else:
        metric_threshold = float(stage1_payload["threshold_summary"]["threshold_value"])
    win_h = int(stage1_payload["win_h"])
    win_w = int(stage1_payload["win_w"])
    stride_h = int(stage1_payload["stride_h"])
    stride_w = int(stage1_payload["stride_w"])
    pure_paths = resolve_paths(pure_dir, stage1_payload["selected_pure_images"])
    mix_paths = resolve_paths(mix_dir, stage1_payload["selected_mix_images"])

    mod = load_l2_module()
    print("[cache] building pure image cache", flush=True)
    pure_cache = build_image_cache(mod, pure_paths, metric_threshold, win_h, win_w, stride_h, stride_w)
    print("[cache] building mix image cache", flush=True)
    mix_cache = build_image_cache(mod, mix_paths, metric_threshold, win_h, win_w, stride_h, stride_w)

    eps_values = np.arange(eps_min, eps_max + 1e-12, eps_step, dtype=np.float64)
    min_samples_values = list(range(min_samples_min, min_samples_max + 1, min_samples_step))
    rows, best_row = search_stage2(
        pure_cache=pure_cache,
        mix_cache=mix_cache,
        metric_threshold=metric_threshold,
        eps_values=eps_values,
        min_samples_values=min_samples_values,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "stage1_json": str(stage1_json),
        "feature_key": "rgb_coord",
        "metric_threshold": float(metric_threshold),
        "score_rule": "maximize mean(pure_area_ratio on pure train images) - mean(pure_area_ratio on mix train images)",
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "eps_min": float(eps_min),
        "eps_max": float(eps_max),
        "eps_step": float(eps_step),
        "min_samples_min": int(min_samples_min),
        "min_samples_max": int(min_samples_max),
        "min_samples_step": int(min_samples_step),
        "best_result": best_row,
    }
    json_path = output_dir / "stage2_rgbcoord_png_search.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_results_csv(rows, output_dir / "stage2_rgbcoord_png_search.csv")
    plot_results(rows, output_dir / "stage2_rgbcoord_png_search_heatmap.png")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search the best Stage2 RGB-coord DBSCAN params on PNG data using the Stage1 PNG threshold."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--stage1_json", type=Path, default=DEFAULT_STAGE1_JSON)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--eps_min", type=float, default=0.001)
    parser.add_argument("--eps_max", type=float, default=0.02)
    parser.add_argument("--eps_step", type=float, default=0.001)
    parser.add_argument("--min_samples_min", type=int, default=2)
    parser.add_argument("--min_samples_max", type=int, default=10)
    parser.add_argument("--min_samples_step", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_stage2_search(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        stage1_json=args.stage1_json,
        output_dir=args.output_dir,
        eps_min=args.eps_min,
        eps_max=args.eps_max,
        eps_step=args.eps_step,
        min_samples_min=args.min_samples_min,
        min_samples_max=args.min_samples_max,
        min_samples_step=args.min_samples_step,
    )
    print(f"Saved stage2 search to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
