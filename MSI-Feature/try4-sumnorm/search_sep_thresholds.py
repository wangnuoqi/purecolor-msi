#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


SUMNORM_MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try/ratio-sw-msi-9-3-comb-norm-2d.py")
DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/pure color-blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/mix color-blf")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try4/results")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


def build_threshold_grid(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0:
        raise ValueError("step must be > 0")
    if stop < start:
        raise ValueError("stop must be >= start")
    count = int(round((stop - start) / step)) + 1
    grid = np.asarray([start + idx * step for idx in range(count)], dtype=np.float64)
    grid[-1] = float(stop)
    return grid


def load_metric_module():
    spec = importlib.util.spec_from_file_location("search_sep_thresholds_sumnorm", SUMNORM_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def enumerate_combos() -> List[Tuple[int, int, int]]:
    return [tuple(combo) for combo in itertools.combinations(range(1, 10), 3)]


def combo_token(combo: Tuple[int, int, int]) -> str:
    return "".join(str(v) for v in combo)


def sample_paths(path: Path, max_images: int) -> List[Path]:
    paths = sorted(path.glob("*.npy"))
    if max_images > 0:
        return paths[:max_images]
    return paths


def plane_spread_metric(mod, pixels: np.ndarray) -> float:
    if pixels.shape[0] == 0:
        return 0.0
    data = pixels.astype(np.float64, copy=False)
    eps = 1e-12
    denom = data.sum(axis=1, keepdims=True)
    safe = np.where(np.abs(denom) > eps, denom, 1.0)
    chroma = data / safe
    chroma[np.abs(denom[:, 0]) <= eps] = 0.0
    u, v = mod._fixed_plane_basis()
    proj_u = chroma @ u
    proj_v = np.abs(chroma @ v)
    q10_u = float(np.percentile(proj_u, 10.0))
    q90_u = float(np.percentile(proj_u, 90.0))
    q10_v = float(np.percentile(proj_v, 10.0))
    q90_v = float(np.percentile(proj_v, 90.0))
    return float((q90_u - q10_u) + (q90_v - q10_v))


def compute_patch_metrics_for_combo(
    mod,
    cube_norm: np.ndarray,
    combo: Tuple[int, int, int],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> np.ndarray:
    cube_3ch = cube_norm[..., [ch - 1 for ch in combo]]
    h, w = cube_3ch.shape[:2]
    ys = mod._sliding_positions(h, win_h, stride_h)
    xs = mod._sliding_positions(w, win_w, stride_w)
    metrics: List[float] = []
    for y0 in ys:
        for x0 in xs:
            y0i = int(y0)
            x0i = int(x0)
            y1 = min(y0i + win_h, h)
            x1 = min(x0i + win_w, w)
            patch = cube_3ch[y0i:y1, x0i:x1, :]
            pixels = patch.reshape(-1, 3)
            metrics.append(plane_spread_metric(mod, pixels))
    return np.asarray(metrics, dtype=np.float64)


def _cache_single_image(
    path_str: str,
    combos: Sequence[Tuple[int, int, int]],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
) -> Tuple[str, Dict[str, np.ndarray]]:
    mod = load_metric_module()
    path = Path(path_str)
    cube = np.load(path)
    cube_norm = mod._normalize_cube(cube)
    out: Dict[str, np.ndarray] = {}
    for combo in combos:
        out[combo_token(combo)] = compute_patch_metrics_for_combo(
            mod=mod,
            cube_norm=cube_norm,
            combo=combo,
            win_h=win_h,
            win_w=win_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )
    return path.name, out


def cache_dataset_metrics(
    paths: Sequence[Path],
    combos: Sequence[Tuple[int, int, int]],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    workers: int,
    label: str,
) -> Dict[str, Dict[str, np.ndarray]]:
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    if workers <= 1:
        mod = load_metric_module()
        for idx, path in enumerate(paths, start=1):
            cube = np.load(path)
            cube_norm = mod._normalize_cube(cube)
            per_combo: Dict[str, np.ndarray] = {}
            for combo in combos:
                per_combo[combo_token(combo)] = compute_patch_metrics_for_combo(
                    mod=mod,
                    cube_norm=cube_norm,
                    combo=combo,
                    win_h=win_h,
                    win_w=win_w,
                    stride_h=stride_h,
                    stride_w=stride_w,
                )
            cache[path.name] = per_combo
            print(f"[cache:{label}] {idx}/{len(paths)} images", flush=True)
        return cache

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                _cache_single_image,
                str(path),
                combos,
                win_h,
                win_w,
                stride_h,
                stride_w,
            )
            for path in paths
        ]
        done = 0
        for fut in as_completed(futures):
            image_name, per_combo = fut.result()
            cache[image_name] = per_combo
            done += 1
            print(f"[cache:{label}] {done}/{len(paths)} images", flush=True)
    return cache


def aggregate_metrics_by_combo(cache: Dict[str, Dict[str, np.ndarray]], combo_tokens: Sequence[str]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for token in combo_tokens:
        merged = [per_combo[token] for per_combo in cache.values() if per_combo[token].size > 0]
        out[token] = np.concatenate(merged, axis=0) if merged else np.zeros((0,), dtype=np.float64)
    return out


def evaluate_combo_thresholds(
    combo_token: str,
    pure_metrics: np.ndarray,
    mix_metrics: np.ndarray,
    threshold_grid: np.ndarray,
    pure_min_rate: float,
    mix_max_rate: float,
) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    best_row: Dict[str, object] | None = None
    for threshold in threshold_grid:
        pure_rate = float(np.mean(pure_metrics < threshold)) if pure_metrics.size else 0.0
        mix_rate = float(np.mean(mix_metrics < threshold)) if mix_metrics.size else 0.0
        sep = float(pure_rate - mix_rate)
        is_valid = pure_rate > pure_min_rate and mix_rate < mix_max_rate
        row = {
            "threshold": float(threshold),
            "pure_rate": pure_rate,
            "mix_rate": mix_rate,
            "sep": sep,
            "is_valid": bool(is_valid),
        }
        rows.append(row)
        if not is_valid:
            continue
        if best_row is None:
            best_row = row
            continue
        if row["sep"] > best_row["sep"]:
            best_row = row
            continue
        if np.isclose(row["sep"], best_row["sep"]) and row["threshold"] < best_row["threshold"]:
            best_row = row

    result: Dict[str, object] = {
        "combo_token": combo_token,
        "num_pure_patches": int(pure_metrics.size),
        "num_mix_patches": int(mix_metrics.size),
        "threshold_rows": rows,
        "has_valid_threshold": best_row is not None,
        "best_threshold": None,
        "best_sep": None,
        "best_pure_rate": None,
        "best_mix_rate": None,
    }
    if best_row is not None:
        result["best_threshold"] = float(best_row["threshold"])
        result["best_sep"] = float(best_row["sep"])
        result["best_pure_rate"] = float(best_row["pure_rate"])
        result["best_mix_rate"] = float(best_row["mix_rate"])
    return result


def select_top_fraction(
    combo_rows: Sequence[Dict[str, object]],
    numerator: int = 1,
    denominator: int = 3,
) -> List[Dict[str, object]]:
    if numerator <= 0 or denominator <= 0 or numerator > denominator:
        raise ValueError("numerator/denominator must define a valid positive fraction")
    valid_rows = [row for row in combo_rows if row["has_valid_threshold"]]
    valid_rows.sort(
        key=lambda row: (
            -float(row["best_sep"]),
            float(row["best_mix_rate"]),
            -float(row["best_pure_rate"]),
            float(row["best_threshold"]),
            str(row["combo_token"]),
        )
    )
    keep_count = int(math.ceil(len(combo_rows) * numerator / denominator))
    return valid_rows[:keep_count]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search per-combo fixed-plane sum-norm thresholds using sep(t).")
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--num_mix", type=int, default=60)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--threshold_start", type=float, default=0.0)
    parser.add_argument("--threshold_stop", type=float, default=0.04)
    parser.add_argument("--threshold_step", type=float, default=0.005)
    parser.add_argument("--pure_min_rate", type=float, default=0.6)
    parser.add_argument("--mix_max_rate", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    threshold_grid = build_threshold_grid(args.threshold_start, args.threshold_stop, args.threshold_step)
    combos = enumerate_combos()
    combo_tokens = [combo_token(combo) for combo in combos]

    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    if not pure_paths:
        raise ValueError(f"No .npy files found in pure_dir: {args.pure_dir}")
    if not mix_paths:
        raise ValueError(f"No .npy files found in mix_dir: {args.mix_dir}")

    pure_cache = cache_dataset_metrics(
        paths=pure_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        workers=args.workers,
        label="pure",
    )
    mix_cache = cache_dataset_metrics(
        paths=mix_paths,
        combos=combos,
        win_h=args.win_h,
        win_w=args.win_w,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        workers=args.workers,
        label="mix",
    )

    pure_agg = aggregate_metrics_by_combo(pure_cache, combo_tokens)
    mix_agg = aggregate_metrics_by_combo(mix_cache, combo_tokens)

    combo_rows = [
        evaluate_combo_thresholds(
            combo_token=token,
            pure_metrics=pure_agg[token],
            mix_metrics=mix_agg[token],
            threshold_grid=threshold_grid,
            pure_min_rate=args.pure_min_rate,
            mix_max_rate=args.mix_max_rate,
        )
        for token in combo_tokens
    ]
    selected_rows = select_top_fraction(combo_rows, numerator=1, denominator=3)

    payload = {
        "metric_name": "(Q90_u - Q10_u) + (Q90_v - Q10_v)",
        "decision_rule": "Sum-normalized patch pixels, patch selected when spread_u + spread_v < threshold",
        "sep_definition": "P(metric < t | patches from pure images) - P(metric < t | patches from mix images)",
        "module": str(SUMNORM_MODULE_PATH),
        "constraints": {
            "pure_min_rate_strict": float(args.pure_min_rate),
            "mix_max_rate_strict": float(args.mix_max_rate),
        },
        "threshold_grid": threshold_grid.tolist(),
        "num_combos_total": len(combo_rows),
        "num_combos_selected": len(selected_rows),
        "selected_fraction": "1/3",
        "selected_combo_tokens": [row["combo_token"] for row in selected_rows],
        "selected_combo_rows": selected_rows,
        "all_combo_rows": combo_rows,
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "sep_threshold_search_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
