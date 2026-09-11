#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_BEFORE_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/pure color"
)
DEFAULT_AFTER_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data/pure color-blf"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/vis/blf_compare_single_channel"
)
DEFAULT_CHANNEL = 4


def load_channel(image_path: Path, channel: int) -> np.ndarray:
    cube = np.load(image_path)
    if cube.ndim != 3:
        raise ValueError(f"expected 3D MSI cube, got shape {cube.shape} from {image_path}")
    if channel < 0 or channel >= cube.shape[-1]:
        raise ValueError(
            f"channel {channel} is out of range for image with {cube.shape[-1]} channels"
        )
    return cube[..., channel].astype(np.float64, copy=False)


def compute_display_range(before: np.ndarray, after: np.ndarray) -> tuple[float, float]:
    stacked = np.concatenate([before.ravel(), after.ravel()])
    vmin = float(np.percentile(stacked, 1.0))
    vmax = float(np.percentile(stacked, 99.0))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def compute_diff_limit(diff: np.ndarray) -> float:
    limit = float(np.max(np.abs(diff))) if diff.size else 1.0
    return 1.0 if limit <= 0 else limit


def render_pair_from_paths(
    before_path: Path,
    after_path: Path,
    channel: int,
    output_path: Path,
) -> Path:
    before = load_channel(before_path, channel)
    after = load_channel(after_path, channel)
    if before.shape != after.shape:
        raise ValueError(
            f"shape mismatch: before {before.shape} vs after {after.shape} for {before_path.name}"
        )

    diff = after - before
    vmin, vmax = compute_display_range(before, after)
    diff_limit = compute_diff_limit(diff)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)

    before_im = axes[0].imshow(before, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Before ch{channel}")
    axes[0].axis("off")
    fig.colorbar(before_im, ax=axes[0], fraction=0.046, pad=0.04)

    after_im = axes[1].imshow(after, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"After ch{channel}")
    axes[1].axis("off")
    fig.colorbar(after_im, ax=axes[1], fraction=0.046, pad=0.04)

    diff_im = axes[2].imshow(diff, cmap="bwr", vmin=-diff_limit, vmax=diff_limit)
    axes[2].set_title(f"After - Before ch{channel}")
    axes[2].axis("off")
    fig.colorbar(diff_im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(before_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_output_path(output_dir: Path, image_name: str, channel: int) -> Path:
    return output_dir / f"{Path(image_name).stem}_ch{channel}_before_after_diff.png"


def resolve_paths(
    before_dir: Path,
    after_dir: Path,
    image_name: str,
) -> tuple[Path, Path]:
    before_path = before_dir / image_name
    after_path = after_dir / image_name
    if not before_path.exists():
        raise FileNotFoundError(f"missing before image: {before_path}")
    if not after_path.exists():
        raise FileNotFoundError(f"missing after image: {after_path}")
    return before_path, after_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Save a single-channel before/after/difference PNG for paired MSI .npy cubes."
    )
    parser.add_argument("--before_dir", type=Path, default=DEFAULT_BEFORE_DIR)
    parser.add_argument("--after_dir", type=Path, default=DEFAULT_AFTER_DIR)
    parser.add_argument("--image_name", required=True, help="Shared .npy filename in both directories.")
    parser.add_argument("--channel", type=int, default=DEFAULT_CHANNEL)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    before_path, after_path = resolve_paths(args.before_dir, args.after_dir, args.image_name)
    output_path = build_output_path(args.output_dir, args.image_name, args.channel)
    saved_path = render_pair_from_paths(
        before_path=before_path,
        after_path=after_path,
        channel=args.channel,
        output_path=output_path,
    )
    print(saved_path)


if __name__ == "__main__":
    main()
