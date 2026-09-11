#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import png
from PIL import Image


DEFAULT_INPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_png")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_resize")
DEFAULT_TARGET_SIZE = (341, 256)  # width, height to match MSI's 256x341 HxW layout


def read_rgb16_png(image_path: Path) -> np.ndarray:
    reader = png.Reader(filename=str(image_path))
    width, height, rows, info = reader.read()
    if info.get("bitdepth") != 16 or info.get("planes") != 3 or info.get("greyscale") or info.get("alpha"):
        raise ValueError(f"Expected 16-bit RGB PNG, got metadata={info} for {image_path}")
    image = np.vstack([np.asarray(row, dtype=np.uint16) for row in rows]).reshape(height, width, 3)
    return image


def resize_rgb16_image(
    image: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint16 image, got dtype={image.dtype}, shape={image.shape}")

    resized_channels = []
    for channel_idx in range(3):
        channel_img = Image.fromarray(image[..., channel_idx], mode="I;16")
        resized_channel = channel_img.resize(target_size, Image.Resampling.BOX)
        resized_channels.append(np.asarray(resized_channel, dtype=np.uint16))
    return np.stack(resized_channels, axis=-1)


def save_rgb16_png(output_path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint16 image, got dtype={image.dtype}, shape={image.shape}")
    height, width, _ = image.shape
    rows = image.reshape(height, width * 3)
    with output_path.open("wb") as f:
        writer = png.Writer(width=width, height=height, bitdepth=16, greyscale=False)
        writer.write(f, rows.tolist())


def process_directory(
    input_dir: Path,
    output_dir: Path,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    overwrite: bool = False,
    limit: int | None = None,
) -> tuple[int, int]:
    png_files = sorted(input_dir.glob("*.png"))
    if limit is not None:
        png_files = png_files[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    for source_path in png_files:
        output_path = output_dir / source_path.name
        if output_path.exists() and not overwrite:
            skipped += 1
            continue

        image = read_rgb16_png(source_path)
        resized = resize_rgb16_image(image, target_size=target_size)
        save_rgb16_png(output_path, resized)
        written += 1

    return written, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resize RGB PNG inputs to match MSI spatial dimensions."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--width", type=int, default=DEFAULT_TARGET_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_TARGET_SIZE[1])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written, skipped = process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_size=(args.width, args.height),
        overwrite=args.overwrite,
        limit=args.limit,
    )
    print(
        f"done written={written} skipped={skipped} "
        f"output_dir={args.output_dir} target_size=({args.width}, {args.height})"
    )


if __name__ == "__main__":
    main()
