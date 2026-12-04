"""Recover exact final region IDs from the selected V6 triptych overlays."""
from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1]
TRIPTYCH = (EXPERIMENT / "v6/results/"
            "v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych/comparison")
DISPLAY = EXPERIMENT.parent / "data/v3/jpg"


def decode_panel_regions(triptych: Image.Image, display: np.ndarray,
                         panel: int) -> np.ndarray:
    """Invert V6's exact nearest-neighbor, 45% region-color overlay."""
    height, width = display.shape[:2]
    if display.shape != (height, width, 3) or panel not in (1, 2):
        raise ValueError("Invalid display or panel")
    scale, remainder = divmod(triptych.width, 3 * width)
    if remainder or scale < 1 or triptych.height != height * scale + 28:
        raise ValueError("Triptych dimensions do not match V6 overlay layout")
    pixels = np.asarray(triptych.convert("RGB"))
    original = pixels[28:, :width * scale].reshape(
        height, scale, width, scale, 3)[:, 0, :, 0]
    if not np.array_equal(original, display):
        raise ValueError("Triptych JPG panel differs from source display")
    overlay = pixels[28:, panel * width * scale:(panel + 1) * width * scale]
    overlay = overlay.reshape(height, scale, width, scale, 3)[:, 0, :, 0]
    regions = np.full((height, width), -1, dtype=np.int32)
    regions[np.all(overlay == display, axis=2)] = 0
    base = display.astype(np.float32)
    # The 10% area cutoff permits at most ten positive region IDs.
    for region_id in range(1, 11):
        hue = ((region_id - 1) * .61803398875 + .08) % 1
        color = np.asarray(colorsys.hsv_to_rgb(hue, .85, 1),
                           dtype=np.float32) * 255
        expected = np.rint(.55 * base + .45 * color).clip(0, 255).astype(np.uint8)
        match = np.all(overlay == expected, axis=2)
        if np.any(match & (regions > 0)):
            raise ValueError("Ambiguous V6 region colors")
        regions[match] = region_id
    if np.any(regions < 0):
        raise ValueError(f"Cannot decode {int((regions < 0).sum())} V6 pixels")
    return regions


def run(output: Path) -> None:
    paths = sorted(TRIPTYCH.glob("*.png"))
    if len(paths) != 834:
        raise ValueError(f"Expected 834 V6 triptychs, found {len(paths)}")
    output.mkdir(parents=True, exist_ok=False)
    for side in ("b", "e"):
        (output / f"{side}_region_ids").mkdir()
    for index, path in enumerate(paths, 1):
        with Image.open(DISPLAY / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"))
        with Image.open(path) as triptych:
            b = decode_panel_regions(triptych, display, 1)
            e = decode_panel_regions(triptych, display, 2)
        Image.fromarray(b.astype(np.uint16)).save(
            output / "b_region_ids" / path.name)
        Image.fromarray(e.astype(np.uint16)).save(
            output / "e_region_ids" / path.name)
        if index % 100 == 0 or index == len(paths):
            print(f"Decoded {index}/{len(paths)}", flush=True)
    (output / "summary.json").write_text(json.dumps({
        "source_triptych": str(TRIPTYCH.resolve()),
        "method": "exact inversion of V6 45% nearest-neighbor region overlay",
        "images": len(paths),
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v6_exact_maps")
    run(parser.parse_args().output)
