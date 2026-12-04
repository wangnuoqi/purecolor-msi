#!/usr/bin/env python3
"""Render an RGB input for annotation without changing its pixel geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image


def read_rgb(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        array = tifffile.imread(path)
    elif suffix == ".png":
        with path.open("rb") as f:
            header = f.read(26)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes([8, 2]):
            raise ValueError("PNG input must be 8-bit RGB; use the source TIFF to render 16-bit RGB")
        with Image.open(path) as im:
            array = np.asarray(im).copy()
    else:
        raise ValueError(f"Expected RGB TIFF or PNG input: {path}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB input, got {array.shape}")
    if array.dtype not in {np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32"), np.dtype("float64")}:
        raise ValueError(f"Unsupported RGB dtype {array.dtype}; preserve the source separately")
    return array


def _to_unit(array: np.ndarray) -> np.ndarray:
    if np.issubdtype(array.dtype, np.integer):
        scale = float(np.iinfo(array.dtype).max)
    elif np.isfinite(array).all() and float(array.min()) >= 0.0 and float(array.max()) <= 1.0:
        scale = 1.0
    else:
        raise ValueError("Float RGB inputs must be finite and in [0, 1]")
    return np.clip(array.astype(np.float64) / scale, 0.0, 1.0)


def render_image(source: str | Path, output: str | Path, gamma: float = 1.0) -> dict:
    source = Path(source)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output exists; choose a new path: {output}")
    if output.suffix.lower() != ".png":
        raise ValueError("Output must use .png extension")
    if output.with_suffix(".json").exists():
        raise ValueError("Metadata output already exists; choose a new path")
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("gamma must be finite and > 0")
    array = read_rgb(source)
    unit = _to_unit(array)
    rendered = np.rint(np.power(unit, 1.0 / gamma) * 255.0).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rendered).save(output, format="PNG")
    metadata = {
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "source_shape_hw": [int(array.shape[0]), int(array.shape[1])],
        "source_channels": 3,
        "source_dtype": str(array.dtype),
        "output_shape_hw": [int(rendered.shape[0]), int(rendered.shape[1])],
        "output_dtype": "uint8",
        "gamma": float(gamma),
        "mapping": "shared full-scale gamma; no resize/crop/channel normalization",
        "source_min": float(np.min(array)),
        "source_max": float(np.max(array)),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()
    try:
        print(json.dumps(render_image(args.source, args.output, args.gamma), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"render_annotation_image: {exc}\n")


if __name__ == "__main__":
    main()
