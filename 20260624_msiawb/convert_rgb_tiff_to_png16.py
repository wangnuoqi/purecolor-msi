#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import png
import tifffile


def save_rgb16_png(path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint16:
        raise ValueError(f"Expected uint16 image, got dtype={image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape={image.shape}")

    height, width, _ = image.shape
    rows = image.reshape(height, width * 3)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        writer = png.Writer(width=width, height=height, bitdepth=16, greyscale=False)
        writer.write(f, rows)


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Convert uint16 RGB TIFF files to 16-bit RGB PNG files.")
    parser.add_argument("--input-dir", type=Path, default=root / "rgb_input")
    parser.add_argument("--output-dir", type=Path, default=root / "rgb_input_png16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    tiff_files = sorted(list(args.input_dir.glob("*.tif")) + list(args.input_dir.glob("*.tiff")))
    if args.limit is not None:
        tiff_files = tiff_files[: args.limit]
    if not tiff_files:
        raise SystemExit(f"No TIFF files found in {args.input_dir}")

    written = 0
    skipped = 0
    for i, src in enumerate(tiff_files, 1):
        dst = args.output_dir / f"{src.stem}.png"
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue

        image = tifffile.imread(src)
        save_rgb16_png(dst, image)
        written += 1

        if i % 50 == 0 or i == len(tiff_files):
            print(f"[{i}/{len(tiff_files)}] written={written} skipped={skipped}")

    print(f"done written={written} skipped={skipped} output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
