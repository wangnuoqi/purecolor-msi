from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import TextIO

import numpy as np


FILENAME_SHAPE_RE = re.compile(r"(?P<width>\d+)x(?P<height>\d+)", re.IGNORECASE)


def infer_raw_shape(path: Path, default_height: int, default_width: int) -> tuple[int, int]:
    match = FILENAME_SHAPE_RE.search(path.stem)
    if match is None:
        return default_height, default_width
    width = int(match.group("width"))
    height = int(match.group("height"))
    return height, width


def read_raw_bayer(path: Path, default_height: int, default_width: int) -> np.ndarray:
    height, width = infer_raw_shape(path, default_height=default_height, default_width=default_width)
    raw = np.fromfile(path, dtype=np.uint16)
    expected_size = height * width
    if raw.size != expected_size:
        raise ValueError(
            f"Raw size mismatch for {path}: got {raw.size} pixels, expected {expected_size} "
            f"from shape {height}x{width}"
        )
    return raw.reshape(height, width)


def _reflect_pad(bayer: np.ndarray) -> np.ndarray:
    return np.pad(bayer.astype(np.float64, copy=False), 1, mode="reflect")


def demosaic_bggr_bilinear(bayer: np.ndarray) -> np.ndarray:
    if bayer.ndim != 2:
        raise ValueError(f"Expected 2D Bayer input, got shape {bayer.shape}")

    padded = _reflect_pad(bayer)
    center = padded[1:-1, 1:-1]
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    up_left = padded[:-2, :-2]
    up_right = padded[:-2, 2:]
    down_left = padded[2:, :-2]
    down_right = padded[2:, 2:]

    row_idx, col_idx = np.indices(bayer.shape)
    blue_mask = (row_idx % 2 == 0) & (col_idx % 2 == 0)
    red_mask = (row_idx % 2 == 1) & (col_idx % 2 == 1)
    green_on_blue_row_mask = (row_idx % 2 == 0) & (col_idx % 2 == 1)
    green_on_red_row_mask = (row_idx % 2 == 1) & (col_idx % 2 == 0)

    red = np.empty_like(center)
    green = np.empty_like(center)
    blue = np.empty_like(center)

    blue[blue_mask] = center[blue_mask]
    green[blue_mask] = (up[blue_mask] + down[blue_mask] + left[blue_mask] + right[blue_mask]) / 4.0
    red[blue_mask] = (
        up_left[blue_mask] + up_right[blue_mask] + down_left[blue_mask] + down_right[blue_mask]
    ) / 4.0

    red[red_mask] = center[red_mask]
    green[red_mask] = (up[red_mask] + down[red_mask] + left[red_mask] + right[red_mask]) / 4.0
    blue[red_mask] = (
        up_left[red_mask] + up_right[red_mask] + down_left[red_mask] + down_right[red_mask]
    ) / 4.0

    green[green_on_blue_row_mask] = center[green_on_blue_row_mask]
    red[green_on_blue_row_mask] = (left[green_on_blue_row_mask] + right[green_on_blue_row_mask]) / 2.0
    blue[green_on_blue_row_mask] = (up[green_on_blue_row_mask] + down[green_on_blue_row_mask]) / 2.0

    green[green_on_red_row_mask] = center[green_on_red_row_mask]
    red[green_on_red_row_mask] = (up[green_on_red_row_mask] + down[green_on_red_row_mask]) / 2.0
    blue[green_on_red_row_mask] = (left[green_on_red_row_mask] + right[green_on_red_row_mask]) / 2.0

    rgb = np.stack([red, green, blue], axis=-1)
    return np.rint(rgb).astype(bayer.dtype)


def print_progress(current: int, total: int, current_path: Path, stream: TextIO = sys.stdout) -> None:
    width = 28
    ratio = 1.0 if total <= 0 else min(max(current / total, 0.0), 1.0)
    filled = int(round(ratio * width))
    bar = "#" * filled + "-" * (width - filled)
    message = f"\r[{bar}] {current}/{total} {current_path.name}"
    if current >= total:
        message += "\n"
    stream.write(message)
    stream.flush()


def convert_one(raw_path: Path, output_path: Path, default_height: int, default_width: int) -> None:
    bayer = read_raw_bayer(raw_path, default_height=default_height, default_width=default_width)
    rgb = demosaic_bggr_bilinear(bayer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, rgb)


def convert_folder(input_dir: Path, output_dir: Path, default_height: int, default_width: int) -> int:
    raw_paths = sorted(p for p in input_dir.glob("*.raw") if p.is_file())
    if not raw_paths:
        raise RuntimeError(f"No .raw files found in {input_dir}")

    converted = 0
    total = len(raw_paths)
    for raw_path in raw_paths:
        output_path = output_dir / f"{raw_path.stem}.npy"
        convert_one(
            raw_path,
            output_path,
            default_height=default_height,
            default_width=default_width,
        )
        converted += 1
        print_progress(converted, total, raw_path)
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert BGGR Bayer raw files to full-resolution RGB .npy arrays."
    )
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory containing .raw files.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to save .npy files.")
    parser.add_argument(
        "--default_height",
        type=int,
        default=768,
        help="Fallback raw height when filename does not contain '<width>x<height>'.",
    )
    parser.add_argument(
        "--default_width",
        type=int,
        default=1024,
        help="Fallback raw width when filename does not contain '<width>x<height>'.",
    )
    args = parser.parse_args()

    converted = convert_folder(
        args.input_dir,
        args.output_dir,
        default_height=args.default_height,
        default_width=args.default_width,
    )
    print(f"Converted: {converted}")
    print(f"Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
