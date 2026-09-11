#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/.runtime-cache")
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


IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data/purecolor_new_blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data/mixcolor_new_blf")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/step1 result l2norm")


def read_image_lossless(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected RGB-like image, got shape {img.shape} from {path}")
    if img.shape[-1] > 3:
        img = img[..., :3]
    return img


def collect_images(path: Path) -> List[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {path}")
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in IMG_SUFFIXES and p.is_file()])


def collect_sample_paths(path: Path, sample_size: int, sample_seed: int) -> List[Path]:
    paths = collect_images(path)
    if not paths:
        raise ValueError(f"No images found in: {path}")
    if sample_size <= 0:
        return paths
    if sample_size > len(paths):
        raise ValueError(f"Requested {sample_size} images from {path}, but only found {len(paths)}")
    rng = random.Random(sample_seed)
    sampled = rng.sample(paths, k=sample_size)
    return sorted(sampled, key=lambda p: p.name)


def sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def l2_normalize_pixels(pixels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    data = pixels.astype(np.float64, copy=False)
    denom = np.linalg.norm(data, axis=1, keepdims=True)
    safe = np.where(denom > eps, denom, 1.0)
    out = data / safe
    out[denom[:, 0] <= eps] = 0.0
    return out


def patch_q_ratio_l2norm(pixels_rgb: np.ndarray, eps: float = 1e-12) -> float:
    if pixels_rgb.shape[0] == 0:
        return 0.0
    pixels = pixels_rgb.astype(np.float64, copy=False)
    valid = np.linalg.norm(pixels, axis=1) > eps
    pixels = pixels[valid]
    if pixels.shape[0] == 0:
        return 0.0
    pixels = l2_normalize_pixels(pixels, eps=eps)
    mean_vec = pixels.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= eps:
        return 0.0
    mean_dir = mean_vec / mean_norm
    projections = pixels @ mean_dir
    q10 = float(np.percentile(projections, 10.0))
    q90 = float(np.percentile(projections, 90.0))
    return float((q90 + eps) / (q10 + eps))


def extract_patch_q_ratios(
    img: np.ndarray,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> np.ndarray:
    h, w = img.shape[:2]
    ys = sliding_positions(h, win_h, stride_h)
    xs = sliding_positions(w, win_w, stride_w)

    q_ratios: List[float] = []
    for y0 in ys:
        for x0 in xs:
            y1 = min(int(y0) + win_h, h)
            x1 = min(int(x0) + win_w, w)
            patch = img[int(y0):y1, int(x0):x1, :3]
            pixels = patch.reshape(-1, 3)
            q_ratios.append(patch_q_ratio_l2norm(pixels))
    return np.asarray(q_ratios, dtype=np.float64)


def summarize_values(values: np.ndarray) -> Dict[str, float | int]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }
    return {
        "count": int(flat.size),
        "mean": float(flat.mean()),
        "median": float(np.median(flat)),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "p10": float(np.percentile(flat, 10.0)),
        "p90": float(np.percentile(flat, 90.0)),
    }


def compute_dataset_qratio_cache(
    paths: Sequence[Path],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Dict[str, np.ndarray]:
    cache: Dict[str, np.ndarray] = {}
    total = len(paths)
    for idx, path in enumerate(paths, start=1):
        img = read_image_lossless(path)
        cache[path.name] = extract_patch_q_ratios(
            img=img,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        if idx % 10 == 0 or idx == total:
            print(f"processed {idx}/{total} from {path.parent.name}", flush=True)
    return cache


def aggregate_cache(cache: Dict[str, np.ndarray]) -> np.ndarray:
    merged = [arr for arr in cache.values() if arr.size > 0]
    return np.concatenate(merged, axis=0) if merged else np.zeros((0,), dtype=np.float64)


def plot_histogram(pure_values: np.ndarray, mix_values: np.ndarray, out_path: Path) -> None:
    all_values = np.concatenate([pure_values, mix_values], axis=0)
    if all_values.size == 0:
        raise ValueError("Cannot plot histogram because both pure and mix values are empty.")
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
    ax.set_xlabel("Patch q-ratio from L2-normalized RGB projection")
    ax.set_ylabel("Density")
    ax.set_title("Step1 Patch q-ratio Distribution (L2-normalized pixels)")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_step1(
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
    pure_paths = collect_sample_paths(pure_dir, sample_size=num_pure, sample_seed=sample_seed)
    mix_paths = collect_sample_paths(mix_dir, sample_size=num_mix, sample_seed=sample_seed + 1)

    pure_cache = compute_dataset_qratio_cache(
        paths=pure_paths,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )
    mix_cache = compute_dataset_qratio_cache(
        paths=mix_paths,
        win_h=win_h,
        win_w=win_w,
        stride_h=stride_h,
        stride_w=stride_w,
    )

    pure_values = aggregate_cache(pure_cache)
    mix_values = aggregate_cache(mix_cache)

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_images_path = output_dir / "selected_images.json"
    selected_images_path.write_text(
        json.dumps(
            {
                "pure_dir": str(pure_dir),
                "mix_dir": str(mix_dir),
                "sample_seed": int(sample_seed),
                "selected_pure_images": [p.name for p in pure_paths],
                "selected_mix_images": [p.name for p in mix_paths],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    per_image_path = output_dir / "per_image_patch_metrics.json"
    per_image_payload = {
        "pure": {name: values.tolist() for name, values in pure_cache.items()},
        "mix": {name: values.tolist() for name, values in mix_cache.items()},
    }
    per_image_path.write_text(
        json.dumps(per_image_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = {
        "pure_dir": str(pure_dir),
        "mix_dir": str(mix_dir),
        "num_selected_pure_images": len(pure_paths),
        "num_selected_mix_images": len(mix_paths),
        "sample_seed": int(sample_seed),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "metric_name": "patch_q_ratio_l2norm_normalized_rgb_projection",
        "pure_summary": summarize_values(pure_values),
        "mix_summary": summarize_values(mix_values),
    }
    summary_path = output_dir / "qratio_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    plot_histogram(pure_values, mix_values, output_dir / "qratio_hist.png")
    return summary_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Step1: sample pure/mix RGB PNGs, extract sliding-window patch q-ratio from "
            "L2-normalized RGB projection, and plot pure vs mix histograms."
        )
    )
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=50)
    parser.add_argument("--num_mix", type=int, default=50)
    parser.add_argument("--win_h", type=int, default=64)
    parser.add_argument("--win_w", type=int, default=64)
    parser.add_argument("--stride_h", type=int, default=32)
    parser.add_argument("--stride_w", type=int, default=32)
    parser.add_argument("--sample_seed", type=int, default=20260609)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_step1(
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
    print(f"Saved summary to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
