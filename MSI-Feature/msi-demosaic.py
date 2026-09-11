from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


RAW_HEIGHT = 768
RAW_WIDTH = 1024
MSI_PATCH_SIZE = 3

DEFAULT_DATA_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data")
DEFAULT_INPUT_FOLDERS = {
    "mix color-raw": "mix color",
    "pure color-raw": "pure color",
}


def read_raw_data(input_file: str | Path) -> np.ndarray:
    raw = np.fromfile(input_file, dtype=np.uint16).reshape(RAW_HEIGHT, RAW_WIDTH)[..., 1:]
    return raw


def msi_demosaic_uint16(img: np.ndarray, patch_size: int = MSI_PATCH_SIZE) -> np.ndarray:
    if img.dtype != np.uint16:
        raise ValueError(f"expected uint16 input, got {img.dtype}")
    height, width = img.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"image shape {img.shape} is not divisible by patch_size={patch_size}"
        )
    demosaiced = img.reshape(
        height // patch_size, patch_size, width // patch_size, patch_size
    )
    demosaiced = demosaiced.transpose(0, 2, 1, 3)
    return demosaiced.reshape(height // patch_size, width // patch_size, patch_size**2)


def read_msi_img_uint16(input_file: str | Path) -> np.ndarray:
    raw = read_raw_data(input_file)
    return msi_demosaic_uint16(raw)


def convert_folder(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped = 0

    for raw_path in sorted(input_dir.glob("*.raw")):
        output_path = output_dir / f"{raw_path.stem}.npy"
        msi = read_msi_img_uint16(raw_path)
        np.save(output_path, msi)
        converted += 1

    return converted, skipped


def process_default_data_tree(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    for input_folder_name, output_folder_name in DEFAULT_INPUT_FOLDERS.items():
        input_dir = data_dir / input_folder_name
        output_dir = data_dir / output_folder_name

        if not input_dir.exists():
            print(f"[skip] missing input dir: {input_dir}")
            continue

        converted, skipped = convert_folder(input_dir, output_dir)
        print(f"[done] {input_folder_name} -> {output_folder_name}")
        print(f"converted: {converted}")
        print(f"skipped: {skipped}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read MSI raw files and save 9-channel uint16 arrays.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Root data directory containing 'mix color-raw' and 'pure color-raw'.",
    )
    args = parser.parse_args()
    process_default_data_tree(args.data_dir)


if __name__ == "__main__":
    main()
