"""Create a training manifest that swaps only the normalized RGB input path."""
from __future__ import annotations

import csv
import argparse
import json
import fcntl
import os
import threading
from pathlib import Path


def create_filtered_manifest(source_manifest: Path, filtered_dir: Path,
                             output_manifest: Path) -> int:
    source_manifest = Path(source_manifest).resolve()
    filtered_dir = Path(filtered_dir).resolve()
    output_manifest = Path(output_manifest).resolve()
    with source_manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        required = {"sample", "image_norm_srgb", "mask", "instance_ids"}
        if not fieldnames or not required.issubset(fieldnames):
            raise ValueError(f"Manifest must contain {sorted(required)}")
        rows = list(reader)

    for row in rows:
        sample = row["sample"]
        image_path = filtered_dir / f"{sample}.png"
        mask_path = (source_manifest.parent / row["mask"]).resolve()
        ids_path = (source_manifest.parent / row["instance_ids"]).resolve()
        for path in (image_path, mask_path, ids_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        row["image_norm_srgb"] = str(image_path)
        row["mask"] = str(mask_path)
        row["instance_ids"] = str(ids_path)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_manifest.with_suffix(
        output_manifest.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_manifest)
    return len(rows)


def ensure_filtered_manifest(source_manifest: Path, filtered_dir: Path,
                             output_manifest: Path) -> tuple[int, bool]:
    """Generate once across DDP ranks; return row count and whether it was created."""
    output_manifest = Path(output_manifest).resolve()
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_manifest.with_suffix(output_manifest.suffix + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if output_manifest.is_file():
            with output_manifest.open(newline="", encoding="utf-8-sig") as stream:
                return max(0, sum(1 for _ in csv.DictReader(stream))), False
        count = create_filtered_manifest(source_manifest, filtered_dir, output_manifest)
        return count, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("config_exp_e.json"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    resolve = lambda key: ((config_path.parent / config[key]).resolve()
                           if not Path(config[key]).is_absolute() else Path(config[key]))
    print("Preparing bilateral training manifest...", flush=True)
    count, _ = ensure_filtered_manifest(resolve("source_manifest"),
                                        resolve("filtered_image_dir"),
                                        resolve("train_csv"))
    print(f"Prepared {count} rows: {resolve('train_csv')}", flush=True)


if __name__ == "__main__":
    main()
