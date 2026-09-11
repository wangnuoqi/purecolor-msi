from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


RAW_HEIGHT = 768
RAW_WIDTH = 1024
MSI_PATCH_SIZE = 3

DEFAULT_DATA_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/Data")
DEFAULT_RAW_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/RAW")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb/dataprocessing")

INPUT_FOLDERS = {
    "mix": "mix color",
    "pure": "pure color",
}


@dataclass(frozen=True)
class WhiteCardPair:
    category: str
    source_npy: Path
    original_raw: Path
    white_raw: Path
    output_npy: Path


def read_raw_data(input_file: str | Path) -> np.ndarray:
    raw = np.fromfile(input_file, dtype=np.uint16).reshape(RAW_HEIGHT, RAW_WIDTH)
    return raw[..., 1:]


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
    return msi_demosaic_uint16(read_raw_data(input_file))


def build_raw_lookup(raw_files: list[Path]) -> dict[str, int]:
    return {raw_path.stem: index for index, raw_path in enumerate(raw_files)}


def discover_white_card_pairs(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[WhiteCardPair]:
    raw_files = sorted(raw_dir.glob("*.raw"))
    raw_lookup = build_raw_lookup(raw_files)
    pairs: list[WhiteCardPair] = []

    for category, folder_name in INPUT_FOLDERS.items():
        input_dir = data_dir / folder_name
        if not input_dir.exists():
            print(f"[skip] missing input dir: {input_dir}")
            continue

        for source_npy in sorted(input_dir.glob("*.npy")):
            original_index = raw_lookup.get(source_npy.stem)
            if original_index is None:
                print(f"[missing-original] {source_npy.name}")
                continue
            if original_index + 1 >= len(raw_files):
                print(f"[missing-white] {source_npy.name}")
                continue

            original_raw = raw_files[original_index]
            white_raw = raw_files[original_index + 1]
            output_npy = output_dir / category / f"{white_raw.stem}.npy"
            pairs.append(
                WhiteCardPair(
                    category=category,
                    source_npy=source_npy,
                    original_raw=original_raw,
                    white_raw=white_raw,
                    output_npy=output_npy,
                )
            )

    return pairs


def write_manifest(pairs: list[WhiteCardPair], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "source_npy",
                "original_raw",
                "white_raw",
                "output_npy",
            ],
        )
        writer.writeheader()
        for pair in pairs:
            writer.writerow(
                {
                    "category": pair.category,
                    "source_npy": str(pair.source_npy),
                    "original_raw": str(pair.original_raw),
                    "white_raw": str(pair.white_raw),
                    "output_npy": str(pair.output_npy),
                }
            )


def convert_pairs(pairs: list[WhiteCardPair], overwrite: bool = False) -> tuple[int, int]:
    converted = 0
    skipped = 0

    for pair in pairs:
        if pair.output_npy.exists() and not overwrite:
            skipped += 1
            print(f"[exists] {pair.output_npy}")
            continue

        pair.output_npy.parent.mkdir(parents=True, exist_ok=True)
        msi = read_msi_img_uint16(pair.white_raw)
        np.save(pair.output_npy, msi)
        converted += 1
        print(f"[converted] {pair.white_raw.name} -> {pair.output_npy}")

    return converted, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find each sample's following white-card RAW and convert it to a 9-channel npy."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "white_card_manifest.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only write the source/original/white-card mapping manifest.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate npy files even when outputs already exist.",
    )
    args = parser.parse_args()

    pairs = discover_white_card_pairs(args.data_dir, args.raw_dir, args.output_dir)
    write_manifest(pairs, args.manifest)
    print(f"[manifest] {args.manifest}")
    print(f"pairs: {len(pairs)}")

    if args.dry_run:
        return

    converted, skipped = convert_pairs(pairs, args.overwrite)
    print(f"converted: {converted}")
    print(f"skipped existing: {skipped}")


if __name__ == "__main__":
    main()
