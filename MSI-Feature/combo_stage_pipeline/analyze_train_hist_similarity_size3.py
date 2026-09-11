#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
TRY2_DIR = ROOT_DIR / "try2-l2norm-thsearch"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(TRY2_DIR) not in sys.path:
    sys.path.insert(0, str(TRY2_DIR))

from combo_pipeline_core import normalize_cube
from combo_stage_pipeline import load_combo_specs_from_selection_json
from search_sep_thresholds import DEFAULT_MIX_DIR, DEFAULT_PURE_DIR


DEFAULT_SELECTION_JSON = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/min_mix_gap_selection_results/min_mix_gap_selection.json"
)
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/hist_train_analysis_size3"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-image histogram similarity for the selected p80 size3 combos, "
            "then visualize each image with its jpg and three hist values."
        )
    )
    parser.add_argument("--selection_json", type=Path, default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--percentile", type=float, default=80.0)
    parser.add_argument("--group_size", type=int, default=3)
    parser.add_argument("--pure_dir", type=Path, default=DEFAULT_PURE_DIR)
    parser.add_argument("--mix_dir", type=Path, default=DEFAULT_MIX_DIR)
    parser.add_argument("--jpg_dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_pure", type=int, default=50, help="Randomly sample N pure images; 0 means all.")
    parser.add_argument("--num_mix", type=int, default=50, help="Randomly sample N mix images; 0 means all.")
    parser.add_argument("--sample_seed", type=int, default=20260522)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--shuffle_patch_size", type=int, default=8)
    parser.add_argument("--hist_bins", type=int, default=32)
    parser.add_argument(
        "--no_per_image_vis",
        action="store_true",
        help="Disable saving one jpg+bar-chart figure per image.",
    )
    return parser


def _sample_paths_with_seed(root: Path, max_images: int, seed: int) -> List[Path]:
    paths = sorted(root.glob("*.npy"))
    if max_images <= 0 or max_images >= len(paths):
        return paths
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(paths), size=max_images, replace=False)
    return [paths[int(idx)] for idx in sorted(indices)]


def _patch_edges(length: int, patch_size: int) -> np.ndarray:
    if patch_size <= 0:
        raise ValueError("patch_size must be > 0")
    if patch_size >= length:
        return np.asarray([0, length], dtype=int)
    edges = list(range(0, length, patch_size))
    if edges[-1] != length:
        edges.append(length)
    return np.asarray(edges, dtype=int)


def _split_into_patches(img: np.ndarray, patch_size: int) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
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
    return patches, boxes


def _pad_to_multiple(img: np.ndarray, patch_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    pad_h = (patch_size - (h % patch_size)) % patch_size
    pad_w = (patch_size - (w % patch_size)) % patch_size
    if pad_h == 0 and pad_w == 0:
        return img
    pad_spec = [(0, pad_h), (0, pad_w)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad_spec, mode="edge")


def _shuffle_and_reassemble(img: np.ndarray, patch_size: int, seed: int) -> np.ndarray:
    img = _pad_to_multiple(img, patch_size)
    patches, boxes = _split_into_patches(img, patch_size)
    if not patches:
        return img.copy()
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(patches))
    shuffled = np.empty_like(img)
    for dst_idx, src_idx in enumerate(permutation):
        x0, y0, x1, y1 = boxes[dst_idx]
        src_patch = patches[int(src_idx)]
        if src_patch.shape[:2] != (y1 - y0, x1 - x0):
            raise ValueError("Patch shape mismatch during reassembly")
        shuffled[y0:y1, x0:x1] = src_patch
    return shuffled


def _compute_patch_histograms(img: np.ndarray, patch_size: int, bins: int) -> np.ndarray:
    patches, _ = _split_into_patches(img, patch_size)
    if not patches:
        return np.zeros((0, bins * img.shape[-1]), dtype=np.float64)
    patch_hists: List[np.ndarray] = []
    for patch in patches:
        hist_parts: List[np.ndarray] = []
        for ch in range(patch.shape[-1]):
            hist, _ = np.histogram(
                patch[..., ch].reshape(-1),
                bins=bins,
                range=(0.0, 1.0),
            )
            hist_parts.append(hist.astype(np.float64))
        patch_hist = np.concatenate(hist_parts, axis=0)
        total = float(patch_hist.sum())
        if total > 0.0:
            patch_hist /= total
        patch_hists.append(patch_hist)
    return np.stack(patch_hists, axis=0)


def _bhattacharyya_distance_mean(histograms: np.ndarray) -> float:
    n = histograms.shape[0]
    if n <= 1:
        return 0.0
    vals: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            coeff = float(np.sum(np.sqrt(histograms[i] * histograms[j])))
            coeff = float(np.clip(coeff, 1e-12, 1.0))
            vals.append(float(-math.log(coeff)))
    return float(np.mean(vals)) if vals else 0.0


def _seed_from_name(image_name: str, combo_token: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{Path(image_name).stem}:{combo_token}".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return (base_seed + offset) % (2**32)


def _jpg_key_from_array_name(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("pure-") or stem.startswith("mix-"):
        stem = stem.split("-", 1)[1]
    return stem.split("_1024x768", 1)[0]


def _load_display_image(array_path: Path, jpg_dir: Path, target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    jpg_path = jpg_dir / f"{_jpg_key_from_array_name(array_path.name)}.jpg"
    if not jpg_path.exists():
        return None
    target_h, target_w = target_hw
    with Image.open(jpg_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def _normalize_for_display(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    buf = img.astype(np.float32, copy=False)
    if buf.size == 0:
        return buf
    min_value = float(buf.min())
    max_value = float(buf.max())
    value_range = max_value - min_value
    if value_range > 0.0:
        normalized = (buf - min_value) / value_range
    else:
        normalized = np.zeros_like(buf, dtype=np.float32)
    normalized = np.clip(normalized, 0.0, 1.0)
    return np.power(normalized, 1.0 / gamma if gamma > 0 else 1.0)


def _display_image_for_cube(array_path: Path, cube: np.ndarray, jpg_dir: Path) -> np.ndarray:
    disp_img = _load_display_image(array_path=array_path, jpg_dir=jpg_dir, target_hw=cube.shape[:2])
    if disp_img is not None:
        return disp_img
    return _normalize_for_display(cube[..., :3])


def _extract_selected_groups(cube: np.ndarray, combo_specs) -> List[Tuple[str, np.ndarray]]:
    cube_norm = normalize_cube(cube)
    groups: List[Tuple[str, np.ndarray]] = []
    for spec in combo_specs:
        channels = [int(ch) - 1 for ch in spec.combo]
        if max(channels) >= cube_norm.shape[-1]:
            raise ValueError(
                f"Image has {cube_norm.shape[-1]} channels but combo {spec.combo_token} needs {spec.combo}"
            )
        groups.append((spec.combo_token, cube_norm[..., channels]))
    return groups


def compute_combo_hist_similarity(
    cube: np.ndarray,
    image_name: str,
    combo_specs,
    patch_size: int,
    shuffle_patch_size: int,
    hist_bins: int,
    base_seed: int,
) -> Dict[str, object]:
    groups = _extract_selected_groups(cube, combo_specs)
    values: List[float] = []
    for combo_token, group in groups:
        seed = _seed_from_name(image_name, combo_token, base_seed)
        shuffled = _shuffle_and_reassemble(group, patch_size=shuffle_patch_size, seed=seed)
        patch_hists = _compute_patch_histograms(shuffled, patch_size=patch_size, bins=hist_bins)
        values.append(_bhattacharyya_distance_mean(patch_hists))

    return {
        "image_name": image_name,
        "group_count": len(values),
        "combo_0_token": str(combo_specs[0].combo_token) if len(combo_specs) > 0 else "",
        "combo_1_token": str(combo_specs[1].combo_token) if len(combo_specs) > 1 else "",
        "combo_2_token": str(combo_specs[2].combo_token) if len(combo_specs) > 2 else "",
        "combo_0_hist_bd_mean": float(values[0]) if len(values) > 0 else 0.0,
        "combo_1_hist_bd_mean": float(values[1]) if len(values) > 1 else 0.0,
        "combo_2_hist_bd_mean": float(values[2]) if len(values) > 2 else 0.0,
        "hist_bd_mean_avg": float(np.mean(values)) if values else 0.0,
    }


def _write_csv(rows: Sequence[Dict[str, object]], out_path: Path, fieldnames: Sequence[str]) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _build_sample_manifest(dataset_paths: Sequence[Tuple[str, Path]]) -> Dict[str, List[str]]:
    return {
        "pure_names": [path.name for label, path in dataset_paths if label == "pure"],
        "mix_names": [path.name for label, path in dataset_paths if label == "mix"],
    }


def _summary_stats(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0, "mean": 0.0, "std": 0.0, "q25": 0.0, "median": 0.0, "q75": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)) if arr.size > 1 else 0.0,
        "q25": float(np.percentile(arr, 25.0)),
        "median": float(np.percentile(arr, 50.0)),
        "q75": float(np.percentile(arr, 75.0)),
    }


def _summarize(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {"total_images": len(rows), "labels": {}}
    for label in ("pure", "mix"):
        subset = [row for row in rows if row["dataset"] == label]
        out["labels"][label] = {
            "count": len(subset),
            "combo_0": _summary_stats([row["combo_0_hist_bd_mean"] for row in subset]),
            "combo_1": _summary_stats([row["combo_1_hist_bd_mean"] for row in subset]),
            "combo_2": _summary_stats([row["combo_2_hist_bd_mean"] for row in subset]),
            "avg": _summary_stats([row["hist_bd_mean_avg"] for row in subset]),
        }
    return out


def _plot_distribution(rows: Sequence[Dict[str, object]], combo_tokens: Sequence[str], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=180)
    colors = {"pure": "#1f77b4", "mix": "#d62728"}
    keys = ["combo_0_hist_bd_mean", "combo_1_hist_bd_mean", "combo_2_hist_bd_mean"]
    for ax, key, token in zip(axes, keys, combo_tokens):
        for label in ("pure", "mix"):
            values = [float(row[key]) for row in rows if row["dataset"] == label]
            if values:
                ax.hist(values, bins=30, alpha=0.45, color=colors[label], label=label, density=True)
        ax.set_title(f"combo {token}")
        ax.set_xlabel("Bhattacharyya distance mean")
        ax.set_ylabel("density")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _plot_boxplot(rows: Sequence[Dict[str, object]], combo_tokens: Sequence[str], out_path: Path) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(11, 5), dpi=180)
    data: List[List[float]] = []
    labels: List[str] = []
    for group_idx, token in enumerate(combo_tokens):
        for label in ("pure", "mix"):
            values = [float(row[f"combo_{group_idx}_hist_bd_mean"]) for row in rows if row["dataset"] == label]
            data.append(values)
            labels.append(f"{token}-{label}")
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Bhattacharyya distance mean")
    ax.set_title("Per-combo hist similarity spread")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _save_per_image_figure(
    array_path: Path,
    cube: np.ndarray,
    row: Dict[str, object],
    combo_tokens: Sequence[str],
    jpg_dir: Path,
    out_path: Path,
) -> None:
    disp_img = _display_image_for_cube(array_path, cube, jpg_dir)
    values = [float(row[f"combo_{idx}_hist_bd_mean"]) for idx in range(3)]
    avg_value = float(row["hist_bd_mean_avg"])
    text_lines = [
        f"dataset: {row['dataset']}",
        f"image: {row['image_name']}",
        "",
        "Bhattacharyya distance mean",
        *[f"combo {token}: {value:.4f}" for token, value in zip(combo_tokens, values)],
        "",
        f"avg: {avg_value:.4f}",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        dpi=180,
        gridspec_kw={"width_ratios": [1.2, 1.0, 0.95]},
    )
    axes[0].imshow(disp_img)
    axes[0].set_axis_off()
    axes[0].set_title(f"{row['dataset']} | {row['image_name']}")

    bars = axes[1].bar(range(3), values, color=["#457b9d", "#2a9d8f", "#e76f51"], width=0.55)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(combo_tokens)
    axes[1].set_ylabel("Bhattacharyya distance mean")
    axes[1].set_ylim(0.0, max(values + [0.05]) * 1.15)
    axes[1].grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.35)
    for bar, value in zip(bars, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    axes[2].axis("off")
    axes[2].text(
        0.02,
        0.98,
        "\n".join(text_lines),
        ha="left",
        va="top",
        fontsize=11,
        family="monospace",
        bbox={"facecolor": "#f7f7f7", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.5"},
    )

    fig.suptitle(f"Hist similarity | avg={avg_value:.4f}", fontsize=13, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _load_dataset_rows(root: Path, label: str, max_images: int, seed: int) -> List[Tuple[str, Path]]:
    return [(label, path) for path in _sample_paths_with_seed(root, max_images=max_images, seed=seed)]


def main() -> None:
    args = build_arg_parser().parse_args()
    combo_specs = load_combo_specs_from_selection_json(
        selection_json=args.selection_json,
        percentile=args.percentile,
        group_size=args.group_size,
    )
    if len(combo_specs) != 3:
        raise ValueError(f"Expected 3 selected combos for p80 size3, got {len(combo_specs)}")

    dataset_paths = _load_dataset_rows(
        args.pure_dir,
        "pure",
        args.num_pure,
        args.sample_seed,
    )
    dataset_paths.extend(
        _load_dataset_rows(
            args.mix_dir,
            "mix",
            args.num_mix,
            args.sample_seed + 1,
        )
    )
    if not dataset_paths:
        raise ValueError("No images found.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_root = output_dir / "visuals"
    vis_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    total_images = len(dataset_paths)
    for idx, (label, path) in enumerate(dataset_paths, start=1):
        cube = np.load(path)
        row = compute_combo_hist_similarity(
            cube=cube,
            image_name=path.name,
            combo_specs=combo_specs,
            patch_size=args.patch_size,
            shuffle_patch_size=args.shuffle_patch_size,
            hist_bins=args.hist_bins,
            base_seed=args.sample_seed,
        )
        row["dataset"] = label
        row["image_path"] = str(path)
        row["channels"] = int(cube.shape[-1]) if cube.ndim == 3 else 0
        row["visual_path"] = ""
        rows.append(row)

        if not args.no_per_image_vis:
            out_path = vis_root / label / f"{path.stem}.png"
            _save_per_image_figure(
                array_path=path,
                cube=cube,
                row=row,
                combo_tokens=[spec.combo_token for spec in combo_specs],
                jpg_dir=args.jpg_dir,
                out_path=out_path,
            )
            row["visual_path"] = str(out_path)
        print(
            f"[hist] processed {idx}/{total_images} | {label} | {path.name}",
            flush=True,
        )

    combo_tokens = [spec.combo_token for spec in combo_specs]
    sample_manifest = _build_sample_manifest(dataset_paths)
    (output_dir / "sample_manifest.json").write_text(
        json.dumps(sample_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "selected_combos.json").write_text(
        json.dumps(
            [
                {"combo_token": spec.combo_token, "combo_channels": list(spec.combo), "stage1_threshold": float(spec.stage1_threshold)}
                for spec in combo_specs
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "hist_similarity_per_image.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "hist_similarity_summary.json").write_text(
        json.dumps(_summarize(rows), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(
        rows,
        output_dir / "hist_similarity_per_image.csv",
        fieldnames=[
            "image_name",
            "image_path",
            "dataset",
            "channels",
            "group_count",
            "combo_0_token",
            "combo_1_token",
            "combo_2_token",
            "combo_0_hist_bd_mean",
            "combo_1_hist_bd_mean",
            "combo_2_hist_bd_mean",
            "hist_bd_mean_avg",
            "visual_path",
        ],
    )
    _plot_distribution(rows, combo_tokens, output_dir / "hist_similarity_distribution.png")
    _plot_boxplot(rows, combo_tokens, output_dir / "hist_similarity_boxplot.png")
    print(f"Saved histogram similarity analysis to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
