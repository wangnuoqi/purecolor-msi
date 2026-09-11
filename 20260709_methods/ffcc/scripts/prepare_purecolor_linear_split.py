#!/usr/bin/env python3
"""Prepare FFCC-format train/test folders from Pure-Color PNG/NPY assets.

This script is non-destructive:
- it never modifies source PNG/NPY files
- it creates a new FFCC-ready dataset under this repository's data/ folder
- it uses symlinks for PNGs by default and writes new TXT label files
- source NPY labels are interpreted as scene white points and converted
  to FFCC illuminant-color labels via per-channel reciprocal + normalization
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_output = repo_root / "data" / "purecolor_linear_split"
    default_images = Path(
        "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_resize"
    )
    default_labels = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_wp")
    default_train = Path(
        "/mnt/d/nuoqi/Pure-Color/20260709_pcanet/Dataset/training.txt"
    )
    default_test = Path("/mnt/d/nuoqi/Pure-Color/20260709_pcanet/Dataset/test.txt")

    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=default_images)
    parser.add_argument("--labels-dir", type=Path, default=default_labels)
    parser.add_argument("--train-list", type=Path, default=default_train)
    parser.add_argument("--test-list", type=Path, default=default_test)
    parser.add_argument("--output-root", type=Path, default=default_output)
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy PNGs instead of creating symlinks.",
    )
    return parser.parse_args()


def read_split_file(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate entries found in {path}")
    return names


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path, copy_images: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def save_label_txt(label_path: Path, txt_path: Path) -> None:
    white_point = np.load(label_path)
    if white_point.shape != (3,):
        raise ValueError(
            f"Expected shape (3,), got {white_point.shape} for {label_path}"
        )
    white_point = np.asarray(white_point, dtype=np.float64)
    if np.any(~np.isfinite(white_point)) or np.any(white_point <= 0):
        raise ValueError(f"Invalid white point for {label_path}: {white_point}")

    # FFCC expects illuminant color, while the source labels are scene white
    # points. Convert by taking the reciprocal channel gains first.
    label = 1.0 / white_point
    norm = np.linalg.norm(label)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Invalid illuminant norm for {label_path}: {label}")
    label = label / norm
    np.savetxt(txt_path, label, fmt="%.10f")


def prepare_split(
    split_name: str,
    names: list[str],
    images_dir: Path,
    labels_dir: Path,
    output_root: Path,
    copy_images: bool,
) -> None:
    split_dir = output_root / split_name
    ensure_clean_dir(split_dir)

    for name in names:
        src_png = images_dir / f"{name}.png"
        src_npy = labels_dir / f"{name}.npy"
        dst_png = split_dir / f"{name}.png"
        dst_txt = split_dir / f"{name}.txt"

        if not src_png.exists():
            raise FileNotFoundError(f"Missing image: {src_png}")
        if not src_npy.exists():
            raise FileNotFoundError(f"Missing label: {src_npy}")

        link_or_copy(src_png, dst_png, copy_images)
        save_label_txt(src_npy, dst_txt)


def main() -> int:
    args = parse_args()
    train_names = read_split_file(args.train_list)
    test_names = read_split_file(args.test_list)

    overlap = set(train_names) & set(test_names)
    if overlap:
      raise ValueError(f"Train/test overlap detected: {sorted(overlap)[:10]}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    prepare_split(
        "train",
        train_names,
        args.images_dir,
        args.labels_dir,
        args.output_root,
        args.copy_images,
    )
    prepare_split(
        "test",
        test_names,
        args.images_dir,
        args.labels_dir,
        args.output_root,
        args.copy_images,
    )

    print(f"Prepared dataset at: {args.output_root}")
    print(f"  train: {len(train_names)} samples")
    print(f"  test: {len(test_names)} samples")
    print(
        "  image mode: "
        + ("copied PNGs" if args.copy_images else "symlinked PNGs")
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
