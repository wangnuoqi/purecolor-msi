#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/stage1/.runtime-cache")
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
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
L2_MODULE_PATH = THIS_DIR / "stage1_q90theta_patch_core.py"
DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/data/purecolor_new_blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/data/mixcolor_new_blf")
DEFAULT_OUTPUT_DIR = THIS_DIR / "results" / "stage1_rgb_png_threshold_search"
DEFAULT_NUM_PURE = 50
DEFAULT_NUM_MIX = 50
IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_l2_module():
    spec = importlib.util.spec_from_file_location("stage1_q90theta_patch_core", L2_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def print_progress(label: str, done: int, total: int) -> None:
    total_safe = max(total, 1)
    width = 28
    filled = int(round(width * done / total_safe))
    bar = "#" * filled + "-" * (width - filled)
    percent = 100.0 * done / total_safe
    end = "\n" if done >= total else "\r"
    print(f"[cache:{label}] [{bar}] {done}/{total} ({percent:5.1f}%)", end=end, flush=True)


def list_image_paths(path: Path) -> List[Path]:
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_SUFFIXES])


def select_sample_paths(path: Path, sample_size: int, sample_seed: int) -> List[Path]:
    paths = list_image_paths(path)
    if not paths:
        raise ValueError(f"No image files found in: {path}")
    if sample_size <= 0:
        return paths
    if sample_size > len(paths):
        raise ValueError(f"Requested {sample_size} images from {path}, but only found {len(paths)}")
    rng = random.Random(sample_seed)
    sampled = rng.sample(paths, k=sample_size)
    return sorted(sampled, key=lambda p: p.name)


def read_rgb_image(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected RGB-like image, got shape {img.shape} from {path}")
    if img.shape[-1] > 3:
        img = img[..., :3]
    return img


def compute_patch_metrics(
    mod,
    cube_norm: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> np.ndarray:
    if cube_norm.ndim != 3 or cube_norm.shape[2] != 3:
        raise ValueError(f"Expected cube shape [H, W, 3], got {tuple(cube_norm.shape)}")
    patch_feats = mod._extract_patch_features(
        cube_3ch=cube_norm,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    return np.asarray([feat.metric for feat in patch_feats], dtype=np.float64)


def cache_dataset_metrics(
    paths: Sequence[Path],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    label: str,
) -> Dict[str, np.ndarray]:
    cache: Dict[str, np.ndarray] = {}
    mod = load_l2_module()
    for idx, path in enumerate(paths, start=1):
        cube = read_rgb_image(path)
        cube_norm = mod._normalize_cube(cube)
        cache[path.name] = compute_patch_metrics(
            mod=mod,
            cube_norm=cube_norm,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        print_progress(label=label, done=idx, total=len(paths))
    return cache


def aggregate_metrics(cache: Dict[str, np.ndarray]) -> np.ndarray:
    merged = [values for values in cache.values() if values.size > 0]
    return np.concatenate(merged, axis=0) if merged else np.zeros((0,), dtype=np.float64)


def candidate_thresholds(pure_metrics: np.ndarray, mix_metrics: np.ndarray) -> np.ndarray:
    all_values = np.unique(np.concatenate([pure_metrics.reshape(-1), mix_metrics.reshape(-1)], axis=0))
    if all_values.size == 0:
        return np.zeros((0,), dtype=np.float64)
    mids = (all_values[:-1] + all_values[1:]) / 2.0 if all_values.size >= 2 else np.zeros((0,), dtype=np.float64)
    return np.unique(np.concatenate([all_values, mids], axis=0))


def search_threshold_curve(pure_metrics: np.ndarray, mix_metrics: np.ndarray) -> List[Dict[str, float]]:
    pure_values = np.asarray(pure_metrics, dtype=np.float64).reshape(-1)
    mix_values = np.asarray(mix_metrics, dtype=np.float64).reshape(-1)
    if pure_values.size == 0 or mix_values.size == 0:
        raise ValueError("Pure and mix metrics must both be non-empty")

    rows: List[Dict[str, float]] = []
    for threshold in candidate_thresholds(pure_values, mix_values):
        pure_keep_rate = float(np.mean(pure_values <= threshold))
        mix_keep_rate = float(np.mean(mix_values <= threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "pure_keep_rate": pure_keep_rate,
                "mix_keep_rate": mix_keep_rate,
                "score": pure_keep_rate - mix_keep_rate,
            }
        )
    return rows


def find_best_threshold(pure_metrics: np.ndarray, mix_metrics: np.ndarray) -> Dict[str, float]:
    rows = search_threshold_curve(pure_metrics, mix_metrics)
    if not rows:
        raise ValueError("No candidate thresholds generated")
    return max(rows, key=lambda row: (row["score"], -row["mix_keep_rate"], -row["threshold"]))


def plot_metric_histogram(
    pure_metrics: np.ndarray,
    mix_metrics: np.ndarray,
    best_threshold: Dict[str, float],
    out_path: Path,
) -> None:
    pure_values = np.asarray(pure_metrics, dtype=np.float64).reshape(-1)
    mix_values = np.asarray(mix_metrics, dtype=np.float64).reshape(-1)
    threshold_value = float(best_threshold["threshold"])

    all_values = np.concatenate([pure_values, mix_values], axis=0)
    if all_values.size == 0:
        raise ValueError("Cannot plot histogram because both pure and mix metrics are empty.")

    lo = float(np.min(all_values))
    hi = float(np.max(all_values))
    if np.isclose(lo, hi):
        hi = lo + 1e-6
    bins = np.linspace(lo, hi, 81)

    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=180)
    ax.hist(
        pure_values,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.5,
        label=f"Pure patches (n={pure_values.size})",
    )
    ax.hist(
        mix_values,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#E45756",
        edgecolor="white",
        linewidth=0.5,
        label=f"Mix patches (n={mix_values.size})",
    )
    ax.axvline(
        threshold_value,
        color="#1F1F1F",
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Best threshold = {threshold_value:.4f}\n"
            f"pure_keep = {float(best_threshold['pure_keep_rate']):.4f}, "
            f"mix_keep = {float(best_threshold['mix_keep_rate']):.4f}"
        ),
    )
    ax.set_xlabel("Patch Q90(theta)")
    ax.set_ylabel("Density")
    ax.set_title("Stage1 Patch Q90(theta) Distribution")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_threshold_search(
    pure_dir: Path,
    mix_dir: Path,
    output_dir: Path,
    num_pure: int,
    num_mix: int,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    sample_seed: int,
) -> Path:
    pure_paths = select_sample_paths(pure_dir, sample_size=num_pure, sample_seed=sample_seed)
    mix_paths = select_sample_paths(mix_dir, sample_size=num_mix, sample_seed=sample_seed + 1)

    pure_cache = cache_dataset_metrics(
        paths=pure_paths,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        label="pure",
    )
    mix_cache = cache_dataset_metrics(
        paths=mix_paths,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
        label="mix",
    )

    pure_metrics = aggregate_metrics(pure_cache)
    mix_metrics = aggregate_metrics(mix_cache)
    best_threshold = find_best_threshold(pure_metrics, mix_metrics)
    threshold_curve = search_threshold_curve(pure_metrics, mix_metrics)

    payload = {
        "metric_name": "Q90(theta)",
        "decision_rule": "Normalize each RGB patch, compute patch Q90(theta), and search threshold by maximizing pure_keep_rate - mix_keep_rate.",
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "num_selected_pure_images": len(pure_paths),
        "num_selected_mix_images": len(mix_paths),
        "selected_pure_images": [path.name for path in pure_paths],
        "selected_mix_images": [path.name for path in mix_paths],
        "sample_seed": int(sample_seed),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "threshold_search": {
            "search_rule": "maximize pure_keep_rate - mix_keep_rate",
            "best_threshold": best_threshold,
            "num_pure_patches": int(pure_metrics.size),
            "num_mix_patches": int(mix_metrics.size),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_metric_histogram(
        pure_metrics=pure_metrics,
        mix_metrics=mix_metrics,
        best_threshold=best_threshold,
        out_path=output_dir / "stage1_qtheta90_histogram.png",
    )
    selected_images_path = output_dir / "selected_search_images.json"
    selected_images_path.write_text(
        json.dumps(
            {
                "pure_dir": str(pure_dir),
                "mix_dir": str(mix_dir),
                "sample_seed": int(sample_seed),
                "selected_pure_images": payload["selected_pure_images"],
                "selected_mix_images": payload["selected_mix_images"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    per_image_path = output_dir / "per_image_patch_metrics.json"
    per_image_payload = {
        "pure": {name: values.tolist() for name, values in pure_cache.items()},
        "mix": {name: values.tolist() for name, values in mix_cache.items()},
    }
    per_image_path.write_text(json.dumps(per_image_payload, ensure_ascii=False), encoding="utf-8")

    curve_path = output_dir / "threshold_search_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=["threshold", "pure_keep_rate", "mix_keep_rate", "score"])
        writer.writeheader()
        writer.writerows(threshold_curve)

    out_path = output_dir / "stage1_qtheta90_threshold_search_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search stage1 threshold for fixed 3-channel RGB PNG data using pure patch Q90(theta) percentile."
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=DEFAULT_NUM_PURE)
    parser.add_argument("--num_mix", type=int, default=DEFAULT_NUM_MIX)
    parser.add_argument("--win_h", type=int, default=64)
    parser.add_argument("--win_w", type=int, default=64)
    parser.add_argument("--stride_h", type=int, default=32)
    parser.add_argument("--stride_w", type=int, default=32)
    parser.add_argument("--sample_seed", type=int, default=20260610)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_threshold_search(
        pure_dir=args.pure_dir,
        mix_dir=args.mix_dir,
        output_dir=args.output_dir,
        num_pure=args.num_pure,
        num_mix=args.num_mix,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        sample_seed=args.sample_seed,
    )
    print(f"Saved results to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
