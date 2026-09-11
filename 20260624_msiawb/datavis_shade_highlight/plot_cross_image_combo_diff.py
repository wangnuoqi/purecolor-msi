from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import plot_patch_chromaticity as ppc


DEFAULT_ROOT = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb")
DEFAULT_OUT_DIR = DEFAULT_ROOT / "datavis_shade_highlight" / "Vis"
DEFAULT_RGB_DIR = DEFAULT_ROOT / "rgb_input_png"


def load_patch_means(npy_paths: list[Path], patch_size: int) -> list[np.ndarray]:
    patch_means_list = []
    for npy_path in npy_paths:
        msi = np.load(npy_path).astype(np.float32, copy=False)
        if msi.ndim != 3 or msi.shape[-1] != 9:
            raise ValueError(f"Expected 9-channel npy, got {msi.shape} for {npy_path}")
        patch_means_list.append(ppc.compute_patch_means(msi, patch_size))
    return patch_means_list


def compute_histogram(points: np.ndarray, bins: int) -> np.ndarray:
    hist, _, _ = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=bins,
        range=((0.0, 1.0), (0.0, 1.0)),
    )
    total = hist.sum()
    if total <= 0:
        return hist
    return hist / total


def pairwise_cloud_distance(points_list: list[np.ndarray], bins: int = 48) -> float:
    histograms = [compute_histogram(points, bins) for points in points_list]
    score = 0.0
    for i in range(len(histograms)):
        for j in range(i + 1, len(histograms)):
            score += float(np.abs(histograms[i] - histograms[j]).sum())
    return score


def combo_points_for_images(
    patch_means_list: list[np.ndarray],
    combo: tuple[int, int, int],
) -> list[np.ndarray]:
    return [ppc.compute_chromaticity_xy(patch_means, combo) for patch_means in patch_means_list]


def rank_combos_by_cross_image_difference(
    patch_means_list: list[np.ndarray],
    combos: list[tuple[int, int, int]] | None = None,
    bins: int = 48,
    num_channels: int = 9,
) -> list[tuple[tuple[int, int, int], float]]:
    if combos is None:
        combos = list(itertools.combinations(range(num_channels), 3))
    ranked: list[tuple[tuple[int, int, int], float]] = []
    for combo in combos:
        points_list = combo_points_for_images(patch_means_list, combo)
        score = pairwise_cloud_distance(points_list, bins=bins)
        ranked.append((combo, score))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def infer_rgb_png_path(npy_path: Path, rgb_dir: Path) -> Path:
    png_path = rgb_dir / f"{npy_path.stem}.png"
    if not png_path.exists():
        raise FileNotFoundError(f"Missing RGB png for {npy_path.name}: {png_path}")
    return png_path


def combined_limits(points_list: list[np.ndarray]) -> tuple[tuple[float, float], tuple[float, float]]:
    merged = np.vstack(points_list)
    return ppc.dynamic_limits(merged)


def plot_ranked_combo(
    npy_paths: list[Path],
    combo: tuple[int, int, int],
    score: float,
    rank_index: int,
    out_path: Path,
    patch_size: int,
    rgb_dir: Path,
) -> None:
    patch_means_list = load_patch_means(npy_paths, patch_size)
    points_list = combo_points_for_images(patch_means_list, combo)
    rgb_paths = [infer_rgb_png_path(npy_path, rgb_dir) for npy_path in npy_paths]
    xlim, ylim = combined_limits(points_list)

    fig, axes = plt.subplots(2, len(npy_paths), figsize=(5 * len(npy_paths), 8), constrained_layout=True)
    for col, (npy_path, rgb_path, points) in enumerate(zip(npy_paths, rgb_paths, points_list)):
        image = np.asarray(Image.open(rgb_path).convert("RGB"))
        axes[0, col].imshow(image)
        axes[0, col].set_title(rgb_path.name)
        axes[0, col].axis("off")

        axes[1, col].scatter(points[:, 0], points[:, 1], s=10, alpha=0.55, linewidths=0)
        axes[1, col].set_xlim(*xlim)
        axes[1, col].set_ylim(*ylim)
        axes[1, col].set_xlabel(f"ch{combo[0] + 1} / sum")
        axes[1, col].set_ylabel(f"ch{combo[1] + 1} / sum")
        axes[1, col].set_title(npy_path.stem)
        axes[1, col].grid(alpha=0.2)
        axes[1, col].set_aspect("equal", adjustable="box")

    fig.suptitle(
        f"Rank {rank_index}: channels {combo[0] + 1}-{combo[1] + 1}-{combo[2] + 1} | dist={score:.4f} | patch={patch_size}",
        fontsize=14,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find the shared 3-channel combos whose chromaticity point clouds differ the most across several MSI images."
    )
    parser.add_argument("--npy", type=Path, nargs="+", required=True, help="Direct npy path(s) in msi_input.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rgb-dir", type=Path, default=DEFAULT_RGB_DIR)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--bins", type=int, default=48)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patch_means_list = load_patch_means(args.npy, args.patch_size)
    ranked = rank_combos_by_cross_image_difference(patch_means_list, bins=args.bins)

    for rank_index, (combo, score) in enumerate(ranked[: args.top_k], start=1):
        out_path = args.out_dir / f"cross_image_rank{rank_index}_ch{combo[0] + 1}{combo[1] + 1}{combo[2] + 1}.png"
        plot_ranked_combo(args.npy, combo, score, rank_index, out_path, args.patch_size, args.rgb_dir)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
