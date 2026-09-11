from __future__ import annotations

import shutil
from pathlib import Path


DATA_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data")
SOURCE_FOLDERS = {
    "mix color-blf": "mix-",
    "pure color-blf": "pure-",
}
OUTPUT_DIR = DATA_DIR / "test-data-blf"


def collect_npy_files() -> tuple[int, int]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0

    for folder_name, prefix in SOURCE_FOLDERS.items():
        source_dir = DATA_DIR / folder_name
        if not source_dir.exists():
            print(f"[skip] missing source dir: {source_dir}")
            skipped += 1
            continue

        for npy_path in sorted(source_dir.glob("*.npy")):
            output_path = OUTPUT_DIR / f"{prefix}{npy_path.name}"
            shutil.copy2(npy_path, output_path)
            copied += 1

    return copied, skipped


def main() -> None:
    copied, skipped = collect_npy_files()
    print(f"output_dir: {OUTPUT_DIR}")
    print(f"copied: {copied}")
    print(f"skipped: {skipped}")


if __name__ == "__main__":
    main()
