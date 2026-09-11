from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


DEFAULT_ROOT = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb")
DEFAULT_MSI_DIR = DEFAULT_ROOT / "msi_input"
DEFAULT_PURE_SOURCE_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/Data/pure color")
DEFAULT_JPG_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/Data/jpg")
DEFAULT_OUT_DIR = DEFAULT_ROOT / "datavis_shade_highlight"


def infer_jpg_path(npy_path: Path, jpg_dir: Path) -> Path:
    prefix = npy_path.stem.split("_", 1)[0]
    jpg_path = jpg_dir / f"{prefix}.jpg"
    if not jpg_path.exists():
        raise FileNotFoundError(f"Missing jpg for {npy_path.name}: {jpg_path}")
    return jpg_path


def compute_patch_means(msi: np.ndarray, patch_size: int) -> np.ndarray:
    height, width, channels = msi.shape
    cropped_h = height - (height % patch_size)
    cropped_w = width - (width % patch_size)
    cropped = msi[:cropped_h, :cropped_w, :]
    reshaped = cropped.reshape(
        cropped_h // patch_size,
        patch_size,
        cropped_w // patch_size,
        patch_size,
        channels,
    )
    return reshaped.mean(axis=(1, 3)).reshape(-1, channels)


def compute_chromaticity_xy(patch_means: np.ndarray, combo: tuple[int, int, int]) -> np.ndarray:
    values = patch_means[:, combo]
    sums = values.sum(axis=1, keepdims=True)
    sums = np.maximum(sums, 1e-8)
    chroma = values / sums
    return chroma[:, :2]


def principal_axis_spread(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    centered = points - points.mean(axis=0, keepdims=True)
    if not np.any(centered):
        return 0.0
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    projections = centered @ axis
    return float(projections.max() - projections.min())


def score_combo_spread(patch_means: np.ndarray, combo: tuple[int, int, int]) -> float:
    points = compute_chromaticity_xy(patch_means, combo)
    return principal_axis_spread(points)


def select_best_combo(
    patch_means: np.ndarray,
    combos: list[tuple[int, int, int]] | None = None,
    num_channels: int = 9,
) -> tuple[tuple[int, int, int], float]:
    if combos is None:
        combos = list(itertools.combinations(range(num_channels), 3))
    best_combo = combos[0]
    best_score = score_combo_spread(patch_means, best_combo)
    for combo in combos[1:]:
        score = score_combo_spread(patch_means, combo)
        if score > best_score:
            best_combo = combo
            best_score = score
    return best_combo, best_score


def choose_channel_combos(num_channels: int = 9, num_combos: int = 5, seed: int = 7) -> list[tuple[int, int, int]]:
    combos = list(itertools.combinations(range(num_channels), 3))
    rng = random.Random(seed)
    return rng.sample(combos, k=min(num_combos, len(combos)))


def dynamic_limits(points: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    xpad = max((xmax - xmin) * 0.08, 0.01)
    ypad = max((ymax - ymin) * 0.08, 0.01)
    return (xmin - xpad, xmax + xpad), (ymin - ypad, ymax + ypad)


def plot_sample(
    npy_path: Path,
    jpg_path: Path,
    out_path: Path,
    patch_size: int,
) -> None:
    msi = np.load(npy_path).astype(np.float32, copy=False)
    if msi.ndim != 3 or msi.shape[-1] != 9:
        raise ValueError(f"Expected 9-channel npy, got {msi.shape} for {npy_path}")
    jpg = np.asarray(Image.open(jpg_path).convert("RGB"))

    patch_means = compute_patch_means(msi, patch_size)
    best_combo, best_score = select_best_combo(patch_means)
    points = compute_chromaticity_xy(patch_means, best_combo)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)

    axes[0].imshow(jpg)
    axes[0].set_title(f"Matched JPG\n{jpg_path.name}")
    axes[0].axis("off")

    axes[1].scatter(points[:, 0], points[:, 1], s=10, alpha=0.55, linewidths=0)
    xlim, ylim = dynamic_limits(points)
    axes[1].set_xlim(*xlim)
    axes[1].set_ylim(*ylim)
    axes[1].set_xlabel(f"ch{best_combo[0]+1} / sum")
    axes[1].set_ylabel(f"ch{best_combo[1]+1} / sum")
    axes[1].set_title(f"Best combo {best_combo[0]+1}-{best_combo[1]+1}-{best_combo[2]+1}\nscore={best_score:.4f}")
    axes[1].grid(alpha=0.2)
    axes[1].set_aspect("equal", adjustable="box")

    fig.suptitle(f"{npy_path.stem}  |  patch={patch_size}", fontsize=14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def select_npy_paths(source_dir: Path, msi_dir: Path, start: int, count: int) -> list[Path]:
    source_paths = sorted(source_dir.glob("*.npy"))
    selected = source_paths[start : start + count]
    result = []
    for source_path in selected:
        candidate = msi_dir / source_path.name
        if not candidate.exists():
            raise FileNotFoundError(f"Missing msi_input file for {source_path.name}: {candidate}")
        result.append(candidate)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the 3-channel combo whose chromaticity scatter has the largest principal-axis spread."
    )
    parser.add_argument("--msi-dir", type=Path, default=DEFAULT_MSI_DIR)
    parser.add_argument("--pure-source-dir", type=Path, default=DEFAULT_PURE_SOURCE_DIR)
    parser.add_argument("--jpg-dir", type=Path, default=DEFAULT_JPG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--start", type=int, default=0, help="0-based offset into sorted pure-color filenames.")
    parser.add_argument("--count", type=int, default=1, help="How many pure-color samples to visualize.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for channel-combination sampling.")
    parser.add_argument("--npy", type=Path, nargs="+", default=None, help="Optional direct npy path(s) in msi_input.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.npy is not None:
        npy_paths = args.npy
    else:
        npy_paths = select_npy_paths(args.pure_source_dir, args.msi_dir, args.start, args.count)

    for npy_path in npy_paths:
        jpg_path = infer_jpg_path(npy_path, args.jpg_dir)
        out_path = args.out_dir / f"{npy_path.stem}_shade_highlight.png"
        plot_sample(npy_path, jpg_path, out_path, args.patch_size)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
