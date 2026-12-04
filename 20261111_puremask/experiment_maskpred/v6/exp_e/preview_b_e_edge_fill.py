"""Show JPG, Exp-B, and edge-filled Exp-E for matching V3 images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_e.infer_exp_e import select_large_components
from exp_e.preview_edge_fill import binary_edges, fill_large_edge_cells
from exp_e.preview_inward_edges import color_overlay, edge_map


ROOT = Path(__file__).resolve().parent


def render(display: np.ndarray, b_panel: Image.Image, e_regions: np.ndarray,
           scale: int) -> Image.Image:
    height, width = e_regions.shape
    panel_size = (width * scale, height * scale)
    canvas = Image.new("RGB", (3 * panel_size[0], panel_size[1] + 28), "white")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(("Input JPG", "Exp-B", "Exp-E edge fill")):
        draw.text((index * panel_size[0] + 4, 8), title, fill="black")
    input_image = Image.fromarray(display).resize(panel_size, Image.Resampling.NEAREST)
    e_image = Image.fromarray(color_overlay(display, e_regions)).resize(
        panel_size, Image.Resampling.NEAREST)
    canvas.paste(input_image, (0, 28))
    canvas.paste(b_panel.resize(panel_size, Image.Resampling.NEAREST),
                 (panel_size[0], 28))
    canvas.paste(e_image, (2 * panel_size[0], 28))
    return canvas


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    source_info = json.loads((args.e_source / "summary.json").read_text())
    filtered_dir = Path(source_info["input"])
    paths = sorted((args.e_source / "color_group_ids").glob("*.png"))
    if not paths:
        raise ValueError(f"No Exp-E group maps in {args.e_source}")
    indices = np.linspace(0, len(paths) - 1, min(args.count, len(paths)), dtype=int)
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True)
    for index in indices:
        path = paths[index]
        with Image.open(path) as image:
            e_groups = np.asarray(image, dtype=np.int32).copy()
        with Image.open(filtered_dir / path.name) as image:
            filtered = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(args.b_comparison / path.name) as image:
            if image.width != 2 * display.shape[1] * args.scale:
                raise ValueError(f"Exp-B comparison scale mismatch: {path.name}")
            b_panel = image.crop((image.width // 2, 28, image.width,
                                  28 + display.shape[0] * args.scale)).copy()
        if filtered.shape != display.shape or e_groups.shape != display.shape[:2]:
            raise ValueError(f"Input size mismatch: {path.name}")
        raw = select_large_components(e_groups, .1, 3)
        edges, _ = binary_edges(edge_map(filtered), args.min_edge_pixels)
        e_result = fill_large_edge_cells(raw, edges, .1)
        render(display, b_panel, e_result, args.scale).save(comparison / path.name)
    (args.output / "summary.json").write_text(json.dumps({
        "images": len(indices), "b_comparison": str(args.b_comparison.resolve()),
        "e_source": str(args.e_source.resolve()),
        "e_input": str(filtered_dir.resolve()),
        "e_postprocess": "large edge-bounded cell fill from preview_edge_fill.py",
        "opening_size": 3, "area_percent": 10,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e-source", type=Path,
                        default=ROOT.parent / "results/v3_bilateral_exp_e_group_first_area10_opening3")
    parser.add_argument("--b-comparison", type=Path,
                        default=ROOT.parent / "results/v3_exp_b_raw_exp_e_filtered/exp_b/comparison")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "results/v3_b_e_edge_fill_triptych_preview")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--min-edge-pixels", type=int, default=8)
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.min_edge_pixels < 1 or args.scale < 1:
        parser.error("Invalid preview settings")
    run(args)


if __name__ == "__main__":
    main()
