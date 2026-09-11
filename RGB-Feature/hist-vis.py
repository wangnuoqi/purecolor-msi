#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from feat_extract_v4 import _patch_edges, _read_image_lossless


def normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    buf = img.astype(np.float32, copy=False)
    min_value = float(buf.min()) if buf.size else 0.0
    max_value = float(buf.max()) if buf.size else 0.0
    value_range = max_value - min_value

    if value_range > 0.0:
        normalized = (buf - min_value) / value_range
    else:
        normalized = np.zeros_like(buf, dtype=np.float32)

    normalized = np.clip(normalized, 0.0, 1.0)
    gamma_exponent = 1.0 / gamma if gamma > 0 else 1.0
    return np.power(normalized, gamma_exponent)


def split_into_patches(img: np.ndarray, patch_size: int) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], Tuple[int, int]]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, patch_size)
    xs = _patch_edges(w, patch_size)

    patches: List[np.ndarray] = []
    boxes: List[Tuple[int, int, int, int]] = []
    for gy in range(len(ys) - 1):
        for gx in range(len(xs) - 1):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            patches.append(img[y0:y1, x0:x1].copy())
            boxes.append((x0, y0, x1, y1))
    return patches, boxes, (len(ys) - 1, len(xs) - 1)


def shuffle_and_reassemble(img: np.ndarray, patch_size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    patches, boxes, _ = split_into_patches(img, patch_size)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(patches))

    shuffled = np.empty_like(img)
    for dst_idx, src_idx in enumerate(permutation):
        x0, y0, x1, y1 = boxes[dst_idx]
        src_patch = patches[int(src_idx)]
        if src_patch.shape[:2] != (y1 - y0, x1 - x0):
            raise ValueError("Patch shape mismatch during reassembly")
        shuffled[y0:y1, x0:x1] = src_patch

    return shuffled, permutation


def compute_rgb_histograms(img: np.ndarray, bins: int) -> Dict[str, np.ndarray]:
    histograms: Dict[str, np.ndarray] = {}
    channel_names = ("R", "G", "B")
    for idx, name in enumerate(channel_names):
        hist, _ = np.histogram(
            img[..., idx].reshape(-1),
            bins=bins,
            range=(0, 256),
        )
        histograms[name] = hist.astype(np.float64)
    return histograms


def compute_patch_histograms(img: np.ndarray, patch_size: int, bins: int) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], Tuple[int, int]]:
    patches, boxes, grid_shape = split_into_patches(img, patch_size)
    patch_hists: List[np.ndarray] = []

    for patch in patches:
        hist_parts: List[np.ndarray] = []
        for ch in range(3):
            hist, _ = np.histogram(
                patch[..., ch].reshape(-1),
                bins=bins,
                range=(0, 256),
            )
            hist_parts.append(hist.astype(np.float64))

        patch_hist = np.concatenate(hist_parts, axis=0)
        total = float(patch_hist.sum())
        if total > 0.0:
            patch_hist /= total
        patch_hists.append(patch_hist)

    return np.stack(patch_hists, axis=0), boxes, grid_shape


def bhattacharyya_matrices(histograms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = histograms.shape[0]
    bc = np.zeros((n, n), dtype=np.float64)
    bd = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            coeff = float(np.sum(np.sqrt(histograms[i] * histograms[j])))
            coeff = float(np.clip(coeff, 1e-12, 1.0))
            bc[i, j] = coeff
            bd[i, j] = float(-np.log(coeff))

    return bc, bd


def _seed_from_name(name: str, base_seed: int) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return (base_seed + offset) % (2**32)


def _draw_grid(ax, boxes: Sequence[Tuple[int, int, int, int]], img_shape: Tuple[int, int, int], color: str = "#ffffff") -> None:
    h, w = img_shape[:2]
    y_edges = sorted({0, h} | {int(b[1]) for b in boxes} | {int(b[3]) for b in boxes})
    x_edges = sorted({0, w} | {int(b[0]) for b in boxes} | {int(b[2]) for b in boxes})

    for y in y_edges:
        ax.plot([0, w], [y, y], color=color, linewidth=0.9, alpha=0.9)
    for x in x_edges:
        ax.plot([x, x], [0, h], color=color, linewidth=0.9, alpha=0.9)


def save_visualization(
    image_name: str,
    original_img: np.ndarray,
    shuffled_img: np.ndarray,
    shuffled_hist: Dict[str, np.ndarray],
    bc: np.ndarray,
    bd: np.ndarray,
    boxes16: Sequence[Tuple[int, int, int, int]],
    grid_shape16: Tuple[int, int],
    permutation: np.ndarray,
    out_path: Path,
) -> Dict[str, float]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = bc.shape[0]
    mask = ~np.eye(n, dtype=bool)
    bc_offdiag = bc[mask]
    bd_offdiag = bd[mask]
    original_disp = normalize_for_display(original_img, gamma=2.2)
    shuffled_disp = normalize_for_display(shuffled_img, gamma=2.2)

    summary = {
        "bc_mean": float(bc_offdiag.mean()) if bc_offdiag.size else 1.0,
        "bc_min": float(bc_offdiag.min()) if bc_offdiag.size else 1.0,
        "bc_max": float(bc_offdiag.max()) if bc_offdiag.size else 1.0,
        "bd_mean": float(bd_offdiag.mean()) if bd_offdiag.size else 0.0,
        "bd_min": float(bd_offdiag.min()) if bd_offdiag.size else 0.0,
        "bd_max": float(bd_offdiag.max()) if bd_offdiag.size else 0.0,
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=180)

    axes[0, 0].imshow(original_disp)
    axes[0, 0].set_title(f"Original\n{image_name}")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(shuffled_disp)
    _draw_grid(axes[0, 1], boxes16, shuffled_disp.shape)
    axes[0, 1].set_title(f"Shuffled 8x8 -> Reassembled\n16x16 Grid: {grid_shape16[1]}x{grid_shape16[0]}")
    axes[0, 1].axis("off")

    bin_edges = np.arange(len(next(iter(shuffled_hist.values()))))
    colors = {"R": "#d62828", "G": "#2a9d8f", "B": "#264653"}
    for name in ("R", "G", "B"):
        axes[0, 2].plot(bin_edges, shuffled_hist[name], color=colors[name], linewidth=1.8, label=name)
    axes[0, 2].set_title("RGB Histogram")
    axes[0, 2].set_xlabel(f"Bin Index ({len(bin_edges)} bins)")
    axes[0, 2].set_ylabel("Pixel Count")
    axes[0, 2].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[0, 2].legend()

    im_bc = axes[1, 0].imshow(bc, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title("Patch-Pair Bhattacharyya Coefficient")
    axes[1, 0].set_xlabel("Patch ID")
    axes[1, 0].set_ylabel("Patch ID")
    fig.colorbar(im_bc, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_bd = axes[1, 1].imshow(bd, cmap="magma")
    axes[1, 1].set_title("Patch-Pair Bhattacharyya Distance")
    axes[1, 1].set_xlabel("Patch ID")
    axes[1, 1].set_ylabel("Patch ID")
    fig.colorbar(im_bd, ax=axes[1, 1], fraction=0.046, pad=0.04)

    axes[1, 2].axis("off")
    stats_text = "\n".join(
        [
            f"8x8 shuffle patches: {len(permutation)}",
            f"16x16 analysis patches: {bc.shape[0]} ({grid_shape16[1]}x{grid_shape16[0]})",
            f"Permutation head: {permutation[:12].tolist()}",
            "",
            f"BC mean/min/max: {summary['bc_mean']:.4f} / {summary['bc_min']:.4f} / {summary['bc_max']:.4f}",
            f"BD mean/min/max: {summary['bd_mean']:.4f} / {summary['bd_min']:.4f} / {summary['bd_max']:.4f}",
            "",
            "BC(P, Q) = sum_i sqrt(p_i * q_i)",
            "BD(P, Q) = -ln(BC(P, Q))",
        ]
    )
    axes[1, 2].text(
        0.0,
        1.0,
        stats_text,
        va="top",
        ha="left",
        fontsize=11,
        family="monospace",
    )
    axes[1, 2].set_title("Summary")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


def process_image(image_path: Path, output_dir: Path, shuffle_patch_size: int, analysis_patch_size: int, bins: int, base_seed: int) -> Dict[str, object]:
    original_img = _read_image_lossless(image_path)
    seed = _seed_from_name(image_path.stem, base_seed)
    shuffled_img, permutation = shuffle_and_reassemble(original_img, patch_size=shuffle_patch_size, seed=seed)
    shuffled_hist = compute_rgb_histograms(shuffled_img, bins=bins)
    patch_hists, boxes16, grid_shape16 = compute_patch_histograms(shuffled_img, patch_size=analysis_patch_size, bins=bins)
    bc, bd = bhattacharyya_matrices(patch_hists)

    figure_path = output_dir / f"{image_path.stem}_hist_bhattacharyya.png"
    summary = save_visualization(
        image_name=image_path.name,
        original_img=original_img,
        shuffled_img=shuffled_img,
        shuffled_hist=shuffled_hist,
        bc=bc,
        bd=bd,
        boxes16=boxes16,
        grid_shape16=grid_shape16,
        permutation=permutation,
        out_path=figure_path,
    )

    metrics = {
        "image": image_path.name,
        "image_size": [int(original_img.shape[1]), int(original_img.shape[0])],
        "shuffle_patch_size": int(shuffle_patch_size),
        "analysis_patch_size": int(analysis_patch_size),
        "hist_bins_per_channel": int(bins),
        "seed": int(seed),
        "permutation": permutation.astype(int).tolist(),
        "grid_shape_16": [int(grid_shape16[0]), int(grid_shape16[1])],
        "bc_matrix": bc.tolist(),
        "bd_matrix": bd.tolist(),
        "summary": summary,
        "figure": str(figure_path),
    }

    json_path = output_dir / f"{image_path.stem}_hist_bhattacharyya.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize shuffled-grid histograms and patch Bhattacharyya metrics.")
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=["pure_0243", "pure_0090", "mix_0264"],
    )
    parser.add_argument("--all", action="store_true", help="Process all images in input_dir.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/hist-vis"),
    )
    parser.add_argument("--shuffle_patch_size", type=int, default=8)
    parser.add_argument("--analysis_patch_size", type=int, default=16)
    parser.add_argument("--bins", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260420)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.all:
        image_paths = sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    else:
        image_paths = []
        for image_id in args.images:
            image_name = image_id if Path(image_id).suffix else f"{image_id}.png"
            image_path = args.input_dir / image_name
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            image_paths.append(image_path)

    all_metrics: List[Dict[str, object]] = []
    for image_path in image_paths:
        metrics = process_image(
            image_path=image_path,
            output_dir=args.output_dir,
            shuffle_patch_size=args.shuffle_patch_size,
            analysis_patch_size=args.analysis_patch_size,
            bins=args.bins,
            base_seed=args.seed,
        )
        all_metrics.append(metrics)

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
