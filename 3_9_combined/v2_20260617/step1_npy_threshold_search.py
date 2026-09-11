#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

THIS_DIR = Path(__file__).resolve().parent
_CACHE_ROOT = THIS_DIR / ".runtime-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_FILE_LIST_CSV = Path("/mnt/d/nuoqi/Pure-Color/visualize_stage2_size3_p1_thresholdsearch_file_list.csv")
DEFAULT_NPY_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/data_nointer")
DEFAULT_OUTPUT_DIR = THIS_DIR / "w64-32"


def load_npy_rgb(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected HxWx3 npy array, got shape {arr.shape} from {path}")
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    return arr


def load_training_file_list_paths(
    file_list_csv: Path,
    npy_dir: Path,
    limit_per_class: int = 50,
) -> tuple[List[Path], List[Path], Dict[str, int]]:
    pure_paths: List[Path] = []
    mix_paths: List[Path] = []
    missing: List[str] = []
    skipped_extra = 0

    with file_list_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "file_name"}
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing columns in {file_list_csv}: {sorted(missing_columns)}")

        for row_idx, row in enumerate(reader, start=2):
            dataset = str(row["dataset"]).strip().lower()
            file_name = Path(str(row["file_name"]).strip()).name
            path = npy_dir / file_name
            if not path.exists():
                missing.append(f"row {row_idx}: dataset={dataset}, file={file_name}")
                continue

            if dataset == "pure":
                if limit_per_class <= 0 or len(pure_paths) < limit_per_class:
                    pure_paths.append(path)
                else:
                    skipped_extra += 1
            elif dataset == "mix":
                if limit_per_class <= 0 or len(mix_paths) < limit_per_class:
                    mix_paths.append(path)
                else:
                    skipped_extra += 1
            else:
                raise ValueError(f"Unsupported dataset value at row {row_idx}: {row['dataset']!r}")

    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} npy files from file list. Examples: {missing[:10]}")
    if not pure_paths or not mix_paths:
        raise ValueError(f"File list must contain both pure and mix samples: {file_list_csv}")

    return pure_paths, mix_paths, {
        "pure_count": len(pure_paths),
        "mix_count": len(mix_paths),
        "limit_per_class": int(limit_per_class),
        "skipped_extra_count": skipped_extra,
    }


def sliding_positions(length: int, win: int, stride: int) -> np.ndarray:
    if win <= 0 or stride <= 0:
        raise ValueError("win and stride must be > 0")
    if win >= length:
        return np.asarray([0], dtype=int)
    starts = list(range(0, length - win + 1, stride))
    if starts[-1] != length - win:
        starts.append(length - win)
    return np.asarray(starts, dtype=int)


def patch_q_ratio(pixels_rgb: np.ndarray, eps: float = 1e-12) -> float:
    if pixels_rgb.shape[0] == 0:
        return 0.0
    pixels = pixels_rgb.astype(np.float64, copy=False)
    valid = np.linalg.norm(pixels, axis=1) > eps
    pixels = pixels[valid]
    if pixels.shape[0] == 0:
        return 0.0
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
    if img.ndim != 3 or img.shape[-1] < 3:
        raise ValueError(f"Expected HxWx3 image, got shape {img.shape}")
    h, w = img.shape[:2]
    ys = sliding_positions(h, win_h, stride_h)
    xs = sliding_positions(w, win_w, stride_w)

    q_ratios: List[float] = []
    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = img[y0i:y1, x0i:x1, :3]
            q_ratios.append(patch_q_ratio(patch.reshape(-1, 3)))
    return np.asarray(q_ratios, dtype=np.float64)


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
        img = load_npy_rgb(path)
        cache[path.name] = extract_patch_q_ratios(
            img=img,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
        if idx % 10 == 0 or idx == total:
            print(f"[q-ratio] processed {idx}/{total} from {path.parent.name}", flush=True)
    return cache


def aggregate_cache(cache: Dict[str, np.ndarray]) -> np.ndarray:
    merged = [arr for arr in cache.values() if arr.size > 0]
    return np.concatenate(merged, axis=0) if merged else np.zeros((0,), dtype=np.float64)


def summarize_values(values: np.ndarray) -> Dict[str, float | int]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "p10": 0.0, "p90": 0.0}
    return {
        "count": int(flat.size),
        "mean": float(flat.mean()),
        "median": float(np.median(flat)),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "p10": float(np.percentile(flat, 10.0)),
        "p90": float(np.percentile(flat, 90.0)),
    }


def candidate_thresholds(threshold_min: float, threshold_max: float, threshold_step: float) -> np.ndarray:
    if threshold_step <= 0:
        raise ValueError("threshold_step must be > 0")
    if threshold_max < threshold_min:
        raise ValueError("threshold_max must be >= threshold_min")
    count = int(np.floor((threshold_max - threshold_min) / threshold_step)) + 1
    values = threshold_min + np.arange(count, dtype=np.float64) * threshold_step
    if values.size == 0 or values[-1] < threshold_max - 1e-12:
        values = np.append(values, float(threshold_max))
    return values


def threshold_search_curve(
    pure_q: np.ndarray,
    mix_q: np.ndarray,
    threshold_min: float = 1.0,
    threshold_max: float = 1.5,
    threshold_step: float = 0.01,
) -> List[Dict[str, float]]:
    pure = np.asarray(pure_q, dtype=np.float64).reshape(-1)
    mix = np.asarray(mix_q, dtype=np.float64).reshape(-1)
    if pure.size == 0 or mix.size == 0:
        raise ValueError("pure_q and mix_q must both be non-empty")

    rows: List[Dict[str, float]] = []
    for threshold in candidate_thresholds(threshold_min, threshold_max, threshold_step):
        pure_keep_rate = float(np.mean(pure <= threshold))
        mix_keep_rate = float(np.mean(mix <= threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "pure_keep_rate": pure_keep_rate,
                "mix_keep_rate": mix_keep_rate,
                "score": pure_keep_rate - mix_keep_rate,
            }
        )
    return rows


def find_best_threshold_from_rows(
    rows: Sequence[Dict[str, float]],
    min_pure_keep_rate: float = 0.0,
) -> Dict[str, float]:
    if not rows:
        raise ValueError("No candidate thresholds generated")
    valid_rows = [row for row in rows if row["pure_keep_rate"] >= min_pure_keep_rate]
    if not valid_rows:
        raise ValueError(
            f"No threshold satisfies pure_keep_rate >= {min_pure_keep_rate:.6f}"
        )
    return dict(max(valid_rows, key=lambda row: (row["score"], -row["mix_keep_rate"], -row["threshold"])))


def write_curve_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "pure_keep_rate", "mix_keep_rate", "score"])
        writer.writeheader()
        writer.writerows(rows)


def plot_curve(rows: Sequence[Dict[str, float]], best: Dict[str, float], out_path: Path) -> None:
    thresholds = np.asarray([row["threshold"] for row in rows], dtype=np.float64)
    pure_keep = np.asarray([row["pure_keep_rate"] for row in rows], dtype=np.float64)
    mix_keep = np.asarray([row["mix_keep_rate"] for row in rows], dtype=np.float64)
    score = np.asarray([row["score"] for row in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=180)
    ax.plot(thresholds, pure_keep, label="pure_keep_rate", color="#4C78A8", linewidth=1.5)
    ax.plot(thresholds, mix_keep, label="mix_keep_rate", color="#E45756", linewidth=1.5)
    ax.plot(thresholds, score, label="score = pure_keep - mix_keep", color="#1F1F1F", linewidth=1.8)
    ax.axvline(best["threshold"], color="#2E8B57", linestyle="--", linewidth=1.2, label=f"best threshold = {best['threshold']:.6f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Rate / Score")
    ax.set_title("Step1 NPY Patch q-ratio Threshold Search")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_histogram(
    pure_values: np.ndarray,
    mix_values: np.ndarray,
    out_path: Path,
    hist_min: float | None = None,
    hist_max: float | None = None,
) -> None:
    all_values = np.concatenate([pure_values, mix_values], axis=0)
    if all_values.size == 0:
        return
    lo = float(np.min(all_values)) if hist_min is None else float(hist_min)
    hi = float(np.max(all_values)) if hist_max is None else float(hist_max)
    if hi <= lo:
        raise ValueError("hist_max must be greater than hist_min")
    if np.isclose(lo, hi):
        hi = lo + 1e-6
    bins = np.linspace(lo, hi, 81)
    pure_plot = pure_values[(pure_values >= lo) & (pure_values <= hi)]
    mix_plot = mix_values[(mix_values >= lo) & (mix_values <= hi)]
    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=180)
    ax.hist(pure_plot, bins=bins, density=True, alpha=0.45, color="#4C78A8", edgecolor="white", linewidth=0.5, label=f"Pure patches in range (n={pure_plot.size}/{pure_values.size})")
    ax.hist(mix_plot, bins=bins, density=True, alpha=0.45, color="#E45756", edgecolor="white", linewidth=0.5, label=f"Mix patches in range (n={mix_plot.size}/{mix_values.size})")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Patch q-ratio from raw RGB projection")
    ax.set_ylabel("Density")
    ax.set_title("Step1 NPY Patch q-ratio Distribution")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_step1(
    file_list_csv: Path,
    npy_dir: Path,
    output_dir: Path,
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    hist_min: float | None,
    hist_max: float | None,
    min_pure_keep_rate: float,
    limit_per_class: int = 50,
) -> Path:
    pure_paths, mix_paths, file_list_summary = load_training_file_list_paths(
        file_list_csv=file_list_csv,
        npy_dir=npy_dir,
        limit_per_class=limit_per_class,
    )
    print("[cache] building pure q-ratio cache", flush=True)
    pure_cache = compute_dataset_qratio_cache(pure_paths, win_h, win_w, stride_h, stride_w)
    print("[cache] building mix q-ratio cache", flush=True)
    mix_cache = compute_dataset_qratio_cache(mix_paths, win_h, win_w, stride_h, stride_w)

    pure_values = aggregate_cache(pure_cache)
    mix_values = aggregate_cache(mix_cache)
    rows = threshold_search_curve(pure_values, mix_values, threshold_min, threshold_max, threshold_step)
    best = find_best_threshold_from_rows(rows, min_pure_keep_rate=min_pure_keep_rate)
    valid_threshold_count = sum(1 for row in rows if row["pure_keep_rate"] >= min_pure_keep_rate)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selected_images.json").write_text(
        json.dumps(
            {
                "file_list_csv": str(file_list_csv),
                "npy_dir": str(npy_dir),
                "limit_per_class": int(limit_per_class),
                "file_list_summary": file_list_summary,
                "selected_pure_images": [p.name for p in pure_paths],
                "selected_mix_images": [p.name for p in mix_paths],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "per_image_patch_metrics.json").write_text(
        json.dumps(
            {
                "pure": {name: values.tolist() for name, values in pure_cache.items()},
                "mix": {name: values.tolist() for name, values in mix_cache.items()},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    payload = {
        "file_list_csv": str(file_list_csv),
        "npy_dir": str(npy_dir),
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
        "num_pure_patches": int(pure_values.size),
        "num_mix_patches": int(mix_values.size),
        "win_h": int(win_h),
        "win_w": int(win_w),
        "stride_h": int(stride_h),
        "stride_w": int(stride_w),
        "metric_name": "patch_q_ratio_raw_rgb_projection",
        "decision_rule": "predict pure patch when q_ratio <= threshold",
        "search_rule": "maximize pure_keep_rate - mix_keep_rate over all training patches",
        "threshold_min": float(threshold_min),
        "threshold_max": float(threshold_max),
        "threshold_step": float(threshold_step),
        "hist_min": None if hist_min is None else float(hist_min),
        "hist_max": None if hist_max is None else float(hist_max),
        "min_pure_keep_rate": float(min_pure_keep_rate),
        "valid_threshold_count": int(valid_threshold_count),
        "best_threshold": best,
        "pure_summary": summarize_values(pure_values),
        "mix_summary": summarize_values(mix_values),
    }
    json_path = output_dir / "threshold_search.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_curve_csv(rows, output_dir / "threshold_search_curve.csv")
    plot_curve(rows, best, output_dir / "threshold_search_plot.png")
    write_histogram(pure_values, mix_values, output_dir / "qratio_hist.png", hist_min=hist_min, hist_max=hist_max)
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step1: read 3-channel RGB .npy training files, compute patch q-ratio, and search threshold."
    )
    parser.add_argument("--file_list_csv", type=Path, default=DEFAULT_FILE_LIST_CSV)
    parser.add_argument("--npy_dir", type=Path, default=DEFAULT_NPY_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit_per_class", type=int, default=50)
    parser.add_argument("--win_h", type=int, default=64)
    parser.add_argument("--win_w", type=int, default=64)
    parser.add_argument("--stride_h", type=int, default=32)
    parser.add_argument("--stride_w", type=int, default=32)
    parser.add_argument("--threshold_min", type=float, default=0.0)
    parser.add_argument("--threshold_max", type=float, default=2.0)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument("--hist_min", type=float, default=0.0)
    parser.add_argument("--hist_max", type=float, default=15.0)
    parser.add_argument("--min_pure_keep_rate", type=float, default=0.7)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_step1(
        file_list_csv=args.file_list_csv,
        npy_dir=args.npy_dir,
        output_dir=args.output_dir,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        hist_min=args.hist_min,
        hist_max=args.hist_max,
        min_pure_keep_rate=args.min_pure_keep_rate,
        limit_per_class=args.limit_per_class,
    )
    print(f"Saved threshold search to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
