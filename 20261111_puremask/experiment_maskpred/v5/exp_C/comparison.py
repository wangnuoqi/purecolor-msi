"""V4-style JPG and per-region overlay comparison panels."""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def paired_display(source: Path, display_dir: Path | None) -> np.ndarray:
    display = source if display_dir is None else display_dir / f"{source.stem}.jpg"
    if not display.is_file():
        raise FileNotFoundError(f"Missing paired display image: {display}")
    with Image.open(display) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def render_comparison(base: np.ndarray, regions: np.ndarray, alpha: float = .45,
                      label: str = "exp-c") -> Image.Image:
    if base.shape[:2] != regions.shape:
        raise ValueError("JPG and predicted regions dimensions differ")
    result = base.astype(np.float32).copy()
    for region_id in np.unique(regions):
        if region_id == 0:
            continue
        hue = ((int(region_id) - 1) * .61803398875 + .08) % 1.
        color = np.asarray(colorsys.hsv_to_rgb(hue, .85, 1.), dtype=np.float32) * 255
        selected = regions == region_id
        result[selected] = (1 - alpha) * result[selected] + alpha * color
    overlay = Image.fromarray(np.rint(result).clip(0, 255).astype(np.uint8))
    height, width = regions.shape
    canvas = Image.new("RGB", (width * 2, height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((2, 4), "JPG", fill="black")
    draw.text((width + 2, 4), label, fill="black")
    canvas.paste(Image.fromarray(base), (0, 22))
    canvas.paste(overlay, (width, 22))
    return canvas
