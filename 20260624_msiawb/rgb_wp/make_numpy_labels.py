#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Convert normalized RGB white-point CSV rows into one .npy label per image."
    )
    parser.add_argument("--csv", type=Path, default=root / "bggr_wp_sumnormalized.csv")
    parser.add_argument("--out-dir", type=Path, default=root)
    parser.add_argument(
        "--columns",
        nargs=3,
        default=("SumNormR", "SumNormG", "SumNormB"),
        metavar=("R", "G", "B"),
        help="CSV columns to write into each RGB label npy.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with args.csv.open(newline="") as f:
        reader = csv.DictReader(f)
        r_col, g_col, b_col = args.columns
        required = {"FileName", r_col, g_col, b_col}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

        for row in reader:
            filename = row["FileName"].strip()
            if not filename:
                continue

            label = np.array(
                [float(row[r_col]), float(row[g_col]), float(row[b_col])],
                dtype=np.float64,
            )
            out_path = args.out_dir / f"{Path(filename).stem}.npy"
            if out_path.exists() and not args.overwrite:
                skipped += 1
                continue

            np.save(out_path, label)
            written += 1

    print(f"wrote={written} skipped={skipped} out_dir={args.out_dir}")


if __name__ == "__main__":
    main()
