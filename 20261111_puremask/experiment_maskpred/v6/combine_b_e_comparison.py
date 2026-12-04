"""Combine existing Exp-B and Exp-E paired comparisons into triptychs."""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path

from PIL import Image, ImageChops
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent


def save_png(image: Image.Image, path: Path, attempts: int = 5) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    for attempt in range(attempts):
        try:
            temporary.write_bytes(buffer.getvalue())
            os.replace(temporary, path)
            return
        except OSError:
            temporary.unlink(missing_ok=True)
            if attempt + 1 == attempts:
                raise
            time.sleep(.1 * (attempt + 1))


def run(source: Path, output: Path, overwrite: bool = False) -> int:
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output}")
    b_dir = source / "exp_b" / "comparison"
    e_dir = source / "exp_e" / "comparison"
    b_paths = sorted(b_dir.glob("*.png"))
    if not b_paths or {path.name for path in b_paths} != {path.name for path in e_dir.glob("*.png")}:
        raise ValueError("Exp-B and Exp-E comparison sets must match")
    comparison = output / "comparison"
    comparison.mkdir(parents=True, exist_ok=overwrite)
    for path in tqdm(b_paths, desc="Combine Exp-B and Exp-E", unit="image"):
        with Image.open(path) as b_image, Image.open(e_dir / path.name) as e_image:
            if b_image.size != e_image.size or b_image.width % 2:
                raise ValueError(f"Comparison size mismatch: {path.name}")
            width = b_image.width // 2
            if ImageChops.difference(b_image.crop((0, 0, width, b_image.height)),
                                     e_image.crop((0, 0, width, e_image.height))).getbbox():
                raise ValueError(f"Original JPG panel mismatch: {path.name}")
            merged = Image.new("RGB", (3 * width, b_image.height), "white")
            merged.paste(b_image.convert("RGB"), (0, 0))
            merged.paste(e_image.crop((width, 0, 2 * width, e_image.height)).convert("RGB"),
                         (2 * width, 0))
            save_png(merged, comparison / path.name)
    metadata = json.loads((source / "summary.json").read_text())
    metadata["source_comparison"] = str(source.resolve())
    metadata["columns"] = ["Original JPG", "Exp-B | unfiltered", "Exp-E | bilateral"]
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return len(b_paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "results/v3_exp_b_raw_exp_e_filtered")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_exp_b_raw_exp_e_filtered_triptych")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing triptych images and summary")
    args = parser.parse_args()
    print(f"Combined {run(args.source, args.output, args.overwrite)} comparisons")


if __name__ == "__main__":
    main()
