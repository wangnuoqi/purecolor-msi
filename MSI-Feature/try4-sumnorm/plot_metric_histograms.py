#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


SUMNORM_MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try/ratio-sw-msi-9-3-comb-norm-2d.py")
DEFAULT_PURE_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/pure color-blf")
DEFAULT_MIX_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/mix color-blf")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try4/results/combo_hist_pages")

PALETTE = {"pure": "#0F4D92", "mix": "#B64342"}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 11
    axes_linewidth: float = 1.6
    font_family: tuple[str, ...] = ("DejaVu Sans", "Helvetica", "Arial", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    style = style or FigureStyle()
    plt.rcParams.update(
        {
            "font.size": style.font_size,
            "font.family": "sans-serif",
            "font.sans-serif": list(style.font_family),
            "axes.linewidth": style.axes_linewidth,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def finalize_png(fig: plt.Figure, out_path: Path, dpi: int = 220) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def load_metric_module():
    spec = importlib.util.spec_from_file_location("sum_norm_histograms", SUMNORM_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def enumerate_combos() -> List[Tuple[int, int, int]]:
    return [(a, b, c) for a in range(1, 10) for b in range(a + 1, 10) for c in range(b + 1, 10)]


def sample_paths(path: Path, max_images: int) -> List[Path]:
    return sorted(path.glob("*.npy"))[:max_images]


def combo_token(combo: Tuple[int, int, int]) -> str:
    return "".join(str(v) for v in combo)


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


def collect_metrics_by_combo(
    mod,
    paths: Sequence[Path],
    combos: Sequence[Tuple[int, int, int]],
    win_h: int,
    win_w: int,
    stride_h: int,
    stride_w: int,
    label: str,
) -> Dict[str, np.ndarray]:
    buffer: Dict[str, List[np.ndarray]] = {combo_token(combo): [] for combo in combos}
    for image_idx, path in enumerate(paths, start=1):
        cube = np.load(path)
        cube_norm = mod._normalize_cube(cube)
        for combo in combos:
            token = combo_token(combo)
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
                    metrics.append(plane_spread_metric(mod, patch.reshape(-1, 3)))
            buffer[token].append(np.asarray(metrics, dtype=np.float64))
        print(f"[collect:{label}] {image_idx}/{len(paths)} images", flush=True)
    return {token: np.concatenate(items, axis=0) if items else np.zeros((0,), dtype=np.float64) for token, items in buffer.items()}


def global_hist_bins(metric_maps: Sequence[Dict[str, np.ndarray]], bin_width: float, upper_percentile: float = 99.0, max_bins: int = 80, min_bins: int = 30) -> np.ndarray:
    arrays: List[np.ndarray] = []
    for metric_map in metric_maps:
        arrays.extend(metric_map.values())
    merged = np.concatenate([arr for arr in arrays if arr.size > 0], axis=0) if arrays else np.zeros((0,), dtype=np.float64)
    if merged.size == 0:
        return np.arange(0.0, 1.0 + bin_width, bin_width, dtype=np.float64)
    merged = merged[np.isfinite(merged)]
    if merged.size == 0:
        return np.arange(0.0, 1.0 + bin_width, bin_width, dtype=np.float64)
    lo = 0.0
    hi = float(np.percentile(merged, upper_percentile))
    hi = max(hi, bin_width)
    effective_width = float(bin_width)
    num_bins = int(round((hi - lo) / effective_width)) if hi > lo else 1
    if num_bins < min_bins and hi > lo:
        effective_width = max((hi - lo) / float(min_bins), 1e-4)
        num_bins = int(round((hi - lo) / effective_width)) if hi > lo else 1
    hi = effective_width * math.ceil(hi / effective_width)
    if num_bins > max_bins:
        effective_width = max((hi - lo) / float(max_bins), 1e-4)
        hi = lo + max_bins * effective_width
    return np.arange(lo, hi + effective_width, effective_width, dtype=np.float64)


def page_pairs(combos: Sequence[Tuple[int, int, int]], pairs_per_page: int = 3) -> List[List[Tuple[int, int, int]]]:
    return [list(combos[idx:idx + pairs_per_page]) for idx in range(0, len(combos), pairs_per_page)]


def plot_combo_hist_pages(
    combos: Sequence[Tuple[int, int, int]],
    pure_metrics: Dict[str, np.ndarray],
    mix_metrics: Dict[str, np.ndarray],
    bins: np.ndarray,
    out_dir: Path,
) -> None:
    pages = page_pairs(combos, pairs_per_page=3)
    xlim = (float(bins[0]), float(bins[-1]))
    for page_idx, combo_page in enumerate(pages, start=1):
        fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True, sharey=True)
        fig.suptitle(f"Patch-level spread metric histograms by combo (page {page_idx}/{len(pages)})", fontsize=14)
        for row_idx in range(3):
            left_ax = axes[row_idx, 0]
            right_ax = axes[row_idx, 1]
            if row_idx >= len(combo_page):
                left_ax.set_axis_off()
                right_ax.set_axis_off()
                continue
            combo = combo_page[row_idx]
            token = combo_token(combo)
            pure_vals = pure_metrics[token]
            mix_vals = mix_metrics[token]
            left_ax.hist(pure_vals, bins=bins, color=PALETTE["pure"], edgecolor="black", linewidth=0.5, alpha=0.9)
            right_ax.hist(mix_vals, bins=bins, color=PALETTE["mix"], edgecolor="black", linewidth=0.5, alpha=0.9)
            left_ax.set_title(f"Pure | combo {token}")
            right_ax.set_title(f"Mix | combo {token}")
            left_ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
            right_ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.3)
            left_ax.set_xlim(*xlim)
            right_ax.set_xlim(*xlim)
            left_ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune=None))
            right_ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune=None))
        for ax in axes[-1, :]:
            ax.set_xlabel("(Q90_u - Q10_u) + (Q90_v - Q10_v)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Patch count")
        finalize_png(fig, out_dir / f"combo_hist_page_{page_idx:02d}")


def write_summary(
    out_path: Path,
    combos: Sequence[Tuple[int, int, int]],
    pure_metrics: Dict[str, np.ndarray],
    mix_metrics: Dict[str, np.ndarray],
    pure_paths: Sequence[Path],
    mix_paths: Sequence[Path],
    args: argparse.Namespace,
) -> None:
    by_combo = {}
    for combo in combos:
        token = combo_token(combo)
        p = pure_metrics[token]
        m = mix_metrics[token]
        by_combo[token] = {
            "pure_count": int(p.size),
            "mix_count": int(m.size),
            "pure_mean": float(np.mean(p)) if p.size else 0.0,
            "mix_mean": float(np.mean(m)) if m.size else 0.0,
            "pure_median": float(np.median(p)) if p.size else 0.0,
            "mix_median": float(np.median(m)) if m.size else 0.0,
            "pure_max": float(np.max(p)) if p.size else 0.0,
            "mix_max": float(np.max(m)) if m.size else 0.0,
        }
    payload = {
        "metric_name": "(Q90_u - Q10_u) + (Q90_v - Q10_v)",
        "module": str(SUMNORM_MODULE_PATH),
        "num_pure_images": len(pure_paths),
        "num_mix_images": len(mix_paths),
        "win_h": int(args.win_h),
        "win_w": int(args.win_w),
        "stride_h": int(args.stride_h),
        "stride_w": int(args.stride_w),
        "bin_width": float(args.bin_width),
        "num_combos": len(combos),
        "combos": [combo_token(combo) for combo in combos],
        "by_combo": by_combo,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot per-combo sum-norm metric histograms for pure/mix datasets using sliding windows.")
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=60)
    parser.add_argument("--num_mix", type=int, default=60)
    parser.add_argument("--win_h", type=int, default=48)
    parser.add_argument("--win_w", type=int, default=48)
    parser.add_argument("--stride_h", type=int, default=24)
    parser.add_argument("--stride_w", type=int, default=24)
    parser.add_argument("--bin_width", type=float, default=0.01)
    args = parser.parse_args()

    apply_publication_style(FigureStyle())
    mod = load_metric_module()
    combos = enumerate_combos()
    pure_paths = sample_paths(args.pure_dir, args.num_pure)
    mix_paths = sample_paths(args.mix_dir, args.num_mix)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pure_metrics = collect_metrics_by_combo(mod, pure_paths, combos, args.win_h, args.win_w, args.stride_h, args.stride_w, "pure")
    mix_metrics = collect_metrics_by_combo(mod, mix_paths, combos, args.win_h, args.win_w, args.stride_h, args.stride_w, "mix")
    bins = global_hist_bins([pure_metrics, mix_metrics], bin_width=args.bin_width)
    plot_combo_hist_pages(combos, pure_metrics, mix_metrics, bins, args.output_dir)
    write_summary(args.output_dir / "combo_hist_summary.json", combos, pure_metrics, mix_metrics, pure_paths, mix_paths, args)
    print(f"Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
