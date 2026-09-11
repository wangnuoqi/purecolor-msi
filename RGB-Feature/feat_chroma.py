#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from feat_extract_v4 import (
    IMG_SUFFIXES,
    _collect_images,
    _global_mid_brightness_mask,
    _patch_edges,
    _read_image_lossless,
)


@dataclass
class PatchChromaFeature:
    patch_id: int
    grid_row: int
    grid_col: int
    bbox: Tuple[int, int, int, int]
    area: int
    valid_area: int
    mean_rg: np.ndarray  # [2]
    chroma_center: np.ndarray  # [2]
    chroma_median_dist: float
    chroma_p90_dist: float
    intensity_span: float
    is_pure: bool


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


def _infer_label_from_path(path: Path) -> Optional[str]:
    low_parts = [part.lower() for part in path.parts]
    for part in reversed(low_parts[-4:]):
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", part) if tok]
        if any(tok == "pure" or tok.startswith("pure") for tok in tokens):
            return "pure"
        if any(tok == "mix" or tok.startswith("mix") for tok in tokens):
            return "mix"

    stem = path.stem.lower()
    if stem.startswith("pure_"):
        return "pure"
    if stem.startswith("mix_"):
        return "mix"
    return None


def _load_label_map(labels_csv: Optional[Path], image_paths: Sequence[Path]) -> Dict[str, str]:
    label_map: Dict[str, str] = {}
    name_set = {p.name for p in image_paths}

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

    for path in image_paths:
        if path.name in label_map:
            continue
        inferred = _infer_label_from_path(path)
        if inferred is not None:
            label_map[path.name] = inferred

    return label_map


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
    gamma_exponent = 1.0 / gamma if gamma > 0 else 1.0
    return np.power(normalized, gamma_exponent)


def _select_patch_pixels(
    patch: np.ndarray,
    patch_mask: np.ndarray,
    min_valid_ratio: float,
    min_valid_pixels: int,
) -> Tuple[np.ndarray, int]:
    pixels = patch.reshape(-1, 3).astype(np.float64)
    mask_flat = patch_mask.reshape(-1)

    valid_count = int(mask_flat.sum())
    total_count = int(mask_flat.size)
    min_need = max(min_valid_pixels, int(total_count * min_valid_ratio))

    if valid_count >= min_need:
        pixels = pixels[mask_flat]

    return pixels, valid_count


def _compute_chroma_feature(
    pixels_rgb: np.ndarray,
    median_dist_threshold: float,
    p90_dist_threshold: float,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, bool]:
    if pixels_rgb.shape[0] == 0:
        zero = np.array([0.0, 0.0], dtype=np.float64)
        return zero, zero, 1.0, 1.0, 0.0, False

    sums = pixels_rgb.sum(axis=1)
    safe_sums = np.where(sums > eps, sums, 1.0)
    rg = pixels_rgb[:, :2] / safe_sums[:, None]
    rg[sums <= eps] = 0.0

    mean_rg = rg.mean(axis=0)
    chroma_center = np.median(rg, axis=0)
    dist = np.linalg.norm(rg - chroma_center[None, :], axis=1)
    chroma_median_dist = float(np.median(dist))
    chroma_p90_dist = float(np.percentile(dist, 90))
    intensity_span = float(np.percentile(sums, 90) - np.percentile(sums, 10))
    is_pure = (
        chroma_median_dist <= median_dist_threshold
        and chroma_p90_dist <= p90_dist_threshold
    )
    return mean_rg, chroma_center, chroma_median_dist, chroma_p90_dist, intensity_span, is_pure


def extract_patch_chroma_features(
    img: np.ndarray,
    patch_size: int = 8,
    brightness_low_percentile: float = 10.0,
    brightness_high_percentile: float = 95.0,
    min_valid_ratio: float = 0.10,
    min_valid_pixels: int = 0,
    median_dist_threshold: float = 0.010,
    p90_dist_threshold: float = 0.020,
    eps: float = 1e-8,
) -> List[PatchChromaFeature]:
    h, w = img.shape[:2]
    ys = _patch_edges(h, patch_size)
    xs = _patch_edges(w, patch_size)
    n_rows = len(ys) - 1
    n_cols = len(xs) - 1

    global_mask = _global_mid_brightness_mask(
        img,
        low_percentile=brightness_low_percentile,
        high_percentile=brightness_high_percentile,
    )

    feats: List[PatchChromaFeature] = []
    patch_id = 0
    for gy in range(n_rows):
        for gx in range(n_cols):
            y0, y1 = int(ys[gy]), int(ys[gy + 1])
            x0, x1 = int(xs[gx]), int(xs[gx + 1])

            patch = img[y0:y1, x0:x1, :3]
            patch_mask = global_mask[y0:y1, x0:x1]
            pixels, valid_area = _select_patch_pixels(
                patch=patch,
                patch_mask=patch_mask,
                min_valid_ratio=min_valid_ratio,
                min_valid_pixels=min_valid_pixels,
            )
            mean_rg, chroma_center, chroma_median_dist, chroma_p90_dist, intensity_span, is_pure = _compute_chroma_feature(
                pixels_rgb=pixels,
                median_dist_threshold=median_dist_threshold,
                p90_dist_threshold=p90_dist_threshold,
                eps=eps,
            )

            feats.append(
                PatchChromaFeature(
                    patch_id=patch_id,
                    grid_row=gy,
                    grid_col=gx,
                    bbox=(x0, y0, x1, y1),
                    area=int((y1 - y0) * (x1 - x0)),
                    valid_area=int(valid_area),
                    mean_rg=mean_rg,
                    chroma_center=chroma_center,
                    chroma_median_dist=float(chroma_median_dist),
                    chroma_p90_dist=float(chroma_p90_dist),
                    intensity_span=float(intensity_span),
                    is_pure=bool(is_pure),
                )
            )
            patch_id += 1

    return feats


def _fuse_patch_mask(
    image_shape: Tuple[int, int],
    patch_feats: Sequence[PatchChromaFeature],
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image_shape
    fused_mask = np.zeros((h, w), dtype=bool)
    claimed_mask = np.zeros((h, w), dtype=bool)

    for feat in patch_feats:
        x0, y0, x1, y1 = feat.bbox
        if feat.is_pure:
            fused_mask[y0:y1, x0:x1] = True
        claimed_mask[y0:y1, x0:x1] = True

    return fused_mask, claimed_mask


def _draw_patch_overlay_on_ax(
    ax,
    img: np.ndarray,
    patch_feats: Sequence[PatchChromaFeature],
    overlay_mask: np.ndarray,
    title: str,
) -> None:
    h, w = img.shape[:2]
    ax.imshow(img)

    y_edges = sorted({0, h} | {int(feat.bbox[1]) for feat in patch_feats} | {int(feat.bbox[3]) for feat in patch_feats})
    x_edges = sorted({0, w} | {int(feat.bbox[0]) for feat in patch_feats} | {int(feat.bbox[2]) for feat in patch_feats})

    for y in y_edges:
        ax.plot([0, w], [y, y], color="#d9d9d9", linewidth=0.35, alpha=0.8)
    for x in x_edges:
        ax.plot([x, x], [0, h], color="#d9d9d9", linewidth=0.35, alpha=0.8)

    if overlay_mask.any():
        overlay_red = np.zeros((h, w, 4), dtype=np.float32)
        overlay_red[overlay_mask, 0] = 1.0
        overlay_red[overlay_mask, 3] = 0.28
        ax.imshow(overlay_red)

    ax.set_title(title)
    ax.set_axis_off()


def _draw_histogram_on_ax(ax, values: np.ndarray, threshold: float, title: str, xlabel: str, color: str) -> None:
    if values.size > 0:
        vmax = max(float(values.max()), threshold)
        bins = np.linspace(0.0, vmax * 1.05 + 1e-12, 40)
        if np.unique(bins).size > 1:
            ax.hist(values, bins=bins, color=color, alpha=0.92, edgecolor="white")
    ax.axvline(threshold, color="#c1121f", linestyle="--", linewidth=1.4, label=f"threshold={threshold:.4f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Patch count")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    ax.legend(loc="upper right")


def _draw_selected_mean_rg_on_ax(ax, selected_mean_rg: np.ndarray) -> None:
    if selected_mean_rg.size > 0:
        ax.scatter(selected_mean_rg[:, 0], selected_mean_rg[:, 1], s=20, c="#2a9d8f", linewidths=0.0, alpha=0.92)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("selected patch mean rg")
    ax.set_xlabel("r = R / (R + G + B)")
    ax.set_ylabel("g = G / (R + G + B)")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)


def _save_chroma_figure(
    disp_img: np.ndarray,
    patch_feats: Sequence[PatchChromaFeature],
    fused_mask: np.ndarray,
    out_path: Path,
    title: str,
    median_dist_threshold: float,
    p90_dist_threshold: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    median_dist = np.asarray([feat.chroma_median_dist for feat in patch_feats], dtype=np.float64)
    selected_mean_rg = np.asarray([feat.mean_rg for feat in patch_feats if feat.is_pure], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), dpi=180)

    axes[0, 0].imshow(disp_img)
    axes[0, 0].set_title("input image")
    axes[0, 0].set_axis_off()

    _draw_patch_overlay_on_ax(
        ax=axes[0, 1],
        img=disp_img,
        patch_feats=patch_feats,
        overlay_mask=fused_mask,
        title="chroma-stable grid mask",
    )
    _draw_histogram_on_ax(
        ax=axes[1, 0],
        values=median_dist,
        threshold=median_dist_threshold,
        title="patch chroma median dist",
        xlabel="median ||rg - median(rg)||",
        color="#457b9d",
    )
    _draw_selected_mean_rg_on_ax(ax=axes[1, 1], selected_mean_rg=selected_mean_rg)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _process_single_image(
    image_path: Path,
    gt_label: str,
    source_name: str,
    output_root: Path,
    patch_size: int,
    brightness_low_percentile: float,
    brightness_high_percentile: float,
    min_valid_ratio: float,
    min_valid_pixels: int,
    median_dist_threshold: float,
    p90_dist_threshold: float,
    eps: float,
) -> Dict[str, object]:
    img = _read_image_lossless(image_path)
    disp_img = _normalize_for_display(img, gamma=2.2)

    patch_feats = extract_patch_chroma_features(
        img=img,
        patch_size=patch_size,
        brightness_low_percentile=brightness_low_percentile,
        brightness_high_percentile=brightness_high_percentile,
        min_valid_ratio=min_valid_ratio,
        min_valid_pixels=min_valid_pixels,
        median_dist_threshold=median_dist_threshold,
        p90_dist_threshold=p90_dist_threshold,
        eps=eps,
    )

    selected_patch_ids = [feat.patch_id for feat in patch_feats if feat.is_pure]
    fused_mask, claimed_mask = _fuse_patch_mask(img.shape[:2], patch_feats)
    median_dist = np.asarray([feat.chroma_median_dist for feat in patch_feats], dtype=np.float64)
    p90_dist = np.asarray([feat.chroma_p90_dist for feat in patch_feats], dtype=np.float64)
    intensity_span = np.asarray([feat.intensity_span for feat in patch_feats], dtype=np.float64)
    fused_positive_pixels = int(fused_mask.sum())
    claimed_pixels = int(claimed_mask.sum())

    case_output_dir = output_root / source_name
    base_name = image_path.stem
    name_suffix = "-blf" if "blf" in source_name.lower() else ""
    title_prefix = (
        f"{source_name} | {base_name} | label={gt_label} | "
        f"pure_win={len(selected_patch_ids)} / {len(patch_feats)} | "
        f"pure_px={fused_positive_pixels} / {claimed_pixels} | "
        f"median<={median_dist_threshold:.4f}, p90<={p90_dist_threshold:.4f}"
    )
    combo_path = case_output_dir / f"{base_name}{name_suffix}.png"

    _save_chroma_figure(
        disp_img=disp_img,
        patch_feats=patch_feats,
        fused_mask=fused_mask,
        out_path=combo_path,
        title=f"{title_prefix} | patch={patch_size}x{patch_size}",
        median_dist_threshold=median_dist_threshold,
        p90_dist_threshold=p90_dist_threshold,
    )

    return {
        "source_name": source_name,
        "image_name": image_path.name,
        "image_path": str(image_path),
        "label": gt_label,
        "patch_size": int(patch_size),
        "brightness_low_percentile": float(brightness_low_percentile),
        "brightness_high_percentile": float(brightness_high_percentile),
        "min_valid_ratio": float(min_valid_ratio),
        "min_valid_pixels": int(min_valid_pixels),
        "median_dist_threshold": float(median_dist_threshold),
        "p90_dist_threshold": float(p90_dist_threshold),
        "eps": float(eps),
        "total_patch_count": int(len(patch_feats)),
        "pure_patch_count": int(len(selected_patch_ids)),
        "pure_patch_ratio": float(len(selected_patch_ids) / max(len(patch_feats), 1)),
        "claimed_pixel_count": claimed_pixels,
        "pure_pixel_count": fused_positive_pixels,
        "pure_pixel_ratio": float(fused_positive_pixels / max(claimed_pixels, 1)),
        "median_dist_mean": float(median_dist.mean()) if median_dist.size else 0.0,
        "median_dist_max": float(median_dist.max()) if median_dist.size else 0.0,
        "p90_dist_mean": float(p90_dist.mean()) if p90_dist.size else 0.0,
        "p90_dist_max": float(p90_dist.max()) if p90_dist.size else 0.0,
        "intensity_span_mean": float(intensity_span.mean()) if intensity_span.size else 0.0,
        "pure_patch_ids": selected_patch_ids,
        "combo_plot": str(combo_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run chromaticity-spread analysis on fixed grid RGB patches and "
            "visualize chroma-stable patches for test_input and testinput-blf."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/test_input"),
            Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/data/split_v1/testinput-blf"),
        ],
        help="One or more image directories.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mnt/d/nuoqi/Pure-Color/RGB-Feature/purecolor-vis/chroma"),
        help="Root directory for exported figures and summaries.",
    )
    parser.add_argument("--patch_size", type=int, default=8)
    parser.add_argument("--brightness_low_percentile", type=float, default=10.0)
    parser.add_argument("--brightness_high_percentile", type=float, default=95.0)
    parser.add_argument("--min_valid_ratio", type=float, default=0.10)
    parser.add_argument("--min_valid_pixels", type=int, default=0)
    parser.add_argument("--median_dist_threshold", type=float, default=0.010)
    parser.add_argument("--p90_dist_threshold", type=float, default=0.020)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max_images", type=int, default=0, help="Use first N images from each input dir.")
    parser.add_argument("--random_sample", type=int, default=0, help="Randomly sample N images from each input dir.")
    parser.add_argument("--sample_seed", type=int, default=20260416)
    args = parser.parse_args()

    if args.patch_size <= 0:
        raise ValueError("--patch_size must be > 0")
    if args.max_images < 0:
        raise ValueError("--max_images must be >= 0")
    if args.random_sample < 0:
        raise ValueError("--random_sample must be >= 0")
    if not (0.0 <= args.brightness_low_percentile <= 100.0):
        raise ValueError("--brightness_low_percentile must be in [0, 100]")
    if not (0.0 <= args.brightness_high_percentile <= 100.0):
        raise ValueError("--brightness_high_percentile must be in [0, 100]")
    if args.brightness_low_percentile > args.brightness_high_percentile:
        raise ValueError("brightness low percentile cannot be greater than high percentile")
    if args.median_dist_threshold < 0.0:
        raise ValueError("--median_dist_threshold must be >= 0")
    if args.p90_dist_threshold < 0.0:
        raise ValueError("--p90_dist_threshold must be >= 0")
    if args.eps <= 0.0:
        raise ValueError("--eps must be > 0")

    rows: List[Dict[str, object]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_path in args.input:
        image_paths = _collect_images(
            path=input_path,
            max_images=args.max_images,
            random_sample=args.random_sample,
            sample_seed=args.sample_seed,
        )
        image_paths = [p for p in image_paths if p.suffix.lower() in IMG_SUFFIXES]
        if not image_paths:
            raise RuntimeError(f"No images found under {input_path}")

        source_name = input_path.stem if input_path.is_dir() else input_path.parent.stem
        labels_csv = input_path / "labels.csv" if input_path.is_dir() else input_path.parent / "labels.csv"
        label_map = _load_label_map(labels_csv if labels_csv.exists() else None, image_paths)

        missing_labels = [p.name for p in image_paths if p.name not in label_map]
        if missing_labels:
            raise RuntimeError(
                f"Missing labels for {len(missing_labels)} images under {input_path}. "
                f"Examples: {missing_labels[:10]}"
            )

        for idx, image_path in enumerate(image_paths, start=1):
            row = _process_single_image(
                image_path=image_path,
                gt_label=label_map[image_path.name],
                source_name=source_name,
                output_root=args.output_dir,
                patch_size=args.patch_size,
                brightness_low_percentile=args.brightness_low_percentile,
                brightness_high_percentile=args.brightness_high_percentile,
                min_valid_ratio=args.min_valid_ratio,
                min_valid_pixels=args.min_valid_pixels,
                median_dist_threshold=args.median_dist_threshold,
                p90_dist_threshold=args.p90_dist_threshold,
                eps=args.eps,
            )
            rows.append(row)

            if idx % 50 == 0 or idx == len(image_paths):
                print(f"processed {idx}/{len(image_paths)} from {source_name}")

    summary_json = args.output_dir / "summary.json"
    summary_csv = args.output_dir / "summary.csv"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    csv_keys = [
        "source_name",
        "image_name",
        "image_path",
        "label",
        "patch_size",
        "brightness_low_percentile",
        "brightness_high_percentile",
        "min_valid_ratio",
        "min_valid_pixels",
        "median_dist_threshold",
        "p90_dist_threshold",
        "eps",
        "total_patch_count",
        "pure_patch_count",
        "pure_patch_ratio",
        "claimed_pixel_count",
        "pure_pixel_count",
        "pure_pixel_ratio",
        "median_dist_mean",
        "median_dist_max",
        "p90_dist_mean",
        "p90_dist_max",
        "intensity_span_mean",
        "combo_plot",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in csv_keys})

    print(f"[Done] exported {len(rows)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
