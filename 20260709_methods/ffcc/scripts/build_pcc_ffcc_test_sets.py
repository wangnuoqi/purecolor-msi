#!/usr/bin/env python3
"""Build FFCC-compatible test folders from PCC split datasets.

For each input split folder, this script:
1. Uses the basenames from numpy_data/*.npy and numpy_labels/*.npy
2. Finds the corresponding PNG in split_v3_pcc/
3. Finds the corresponding GT JSON in gt(1)/gt/
4. Writes FFCC-style files:
   - sample.png
   - sample.txt
   - sample_filename.txt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        required=True,
        help="Absolute paths to split_v3_* dataset folders.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Directory containing the source PNG files.",
    )
    parser.add_argument(
        "--gt-root",
        type=Path,
        required=True,
        help="Directory containing GT JSON files with the illuma field.",
    )
    parser.add_argument(
        "--ffcc-data-root",
        type=Path,
        required=True,
        help="Output root inside ffcc/data.",
    )
    return parser.parse_args()


def resolve_label_dir(split_root: Path) -> Path:
    candidates = [split_root / "numpy_labels", split_root / "numpy_label"]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No numpy_labels/ or numpy_label/ found under {split_root}")


def load_illuma(json_path: Path) -> np.ndarray:
    with json_path.open("r", encoding="utf-8") as fp:
        obj = json.load(fp)
    if "illuma" not in obj:
        raise KeyError(f"Missing 'illuma' in {json_path}")
    arr = np.asarray(obj["illuma"], dtype=np.float64).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"Expected illuma shape (3,), got {arr.shape} in {json_path}")
    return arr


def build_one_split(split_root: Path, image_root: Path, gt_root: Path, ffcc_data_root: Path) -> dict:
    data_dir = split_root / "numpy_data"
    label_dir = resolve_label_dir(split_root)
    out_dir = ffcc_data_root / split_root.name
    out_dir.mkdir(parents=True, exist_ok=True)

    data_map = {p.stem: p for p in sorted(data_dir.glob("*.npy"))}
    label_map = {p.stem: p for p in sorted(label_dir.glob("*.npy"))}

    names = sorted(set(data_map) & set(label_map))
    if len(names) != len(data_map) or len(names) != len(label_map):
        missing_data = sorted(set(label_map) - set(data_map))
        missing_label = sorted(set(data_map) - set(label_map))
        raise RuntimeError(
            f"Split {split_root.name} has mismatched basenames. "
            f"missing_data={missing_data[:5]}, missing_label={missing_label[:5]}"
        )

    max_label_delta = 0.0
    for i, name in enumerate(names, start=1):
        png_src = image_root / f"{name}.png"
        gt_src = gt_root / f"{name}.json"
        if not png_src.exists():
            raise FileNotFoundError(png_src)
        if not gt_src.exists():
            raise FileNotFoundError(gt_src)

        # Keep a sanity check against the split's own numpy labels, but use JSON GT as requested.
        np_label = np.load(label_map[name], allow_pickle=True).astype(np.float64).reshape(-1)
        illuma = load_illuma(gt_src)
        if np_label.shape == (3,):
            max_label_delta = max(max_label_delta, float(np.max(np.abs(np_label - illuma))))

        shutil.copy2(png_src, out_dir / f"{name}.png")
        np.savetxt(out_dir / f"{name}.txt", illuma.reshape(3, 1), fmt="%.10f")
        (out_dir / f"{name}_filename.txt").write_text(str(png_src) + "\n", encoding="utf-8")

        if i % 250 == 0 or i == len(names):
            print(f"[{split_root.name}] {i}/{len(names)}")

    metadata = {
        "split_root": str(split_root),
        "data_dir": str(data_dir),
        "label_dir": str(label_dir),
        "image_root": str(image_root),
        "gt_root": str(gt_root),
        "count": len(names),
        "max_abs_delta_between_numpy_label_and_json_illuma": max_label_delta,
    }
    (out_dir / "conversion_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    args = parse_args()
    image_root = args.image_root.resolve()
    gt_root = args.gt_root.resolve()
    ffcc_data_root = args.ffcc_data_root.resolve()

    summaries = []
    for split in args.splits:
        split_root = Path(split).resolve()
        print(f"Building {split_root.name} ...")
        summaries.append(build_one_split(split_root, image_root, gt_root, ffcc_data_root))

    print(json.dumps(summaries, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
