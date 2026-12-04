"""Render V6 B/E/C comparisons from the saved V6 B/E and V7 C region maps."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from preview import (EXPERIMENT, ROOT, V7, fuse_regions, fusion_display_regions,
                     read_rgb, region_overlay)


def main():
    v6_maps = ROOT / "results/v6_exact_maps"
    triptychs = (EXPERIMENT / "v6/results"
                 / "v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych/comparison")
    v7_results = V7 / "results/v6_b_e_v7_b_c_comparison"
    display_dir = EXPERIMENT.parent / "data/v3/jpg"
    maps = (v6_maps / "b_region_ids", v6_maps / "e_region_ids",
            v7_results / "v7_c_region_ids")
    names = {path.name for path in maps[0].glob("*.png")}
    for directory in (*maps[1:], triptychs, v7_results / "comparison"):
        if {path.name for path in directory.glob("*.png")} != names:
            raise ValueError(f"Region map and comparison file sets differ: {directory}")
    if not names:
        raise ValueError("No saved maps found")

    output = ROOT / "results/v6b_v6e_v7c_fusion_drop20_min5/comparison"
    output.mkdir(parents=True, exist_ok=True)

    def render(name):
        display = read_rgb(display_dir / name.replace(".png", ".jpg"))
        height, width = display.shape[:2]
        w, h = width * 3, height * 3
        regions = []
        for directory in maps:
            with Image.open(directory / name) as image:
                regions.append(np.array(image, dtype=np.int32))
        b, e, c = regions
        if any(region.shape != (height, width) for region in regions):
            raise ValueError(f"Image and region map dimensions differ: {name}")

        canvas = Image.new("RGB", (6 * w, 28 + h), "white")
        with Image.open(triptychs / name) as original:
            canvas.paste(original.crop((0, 28, 3 * w, 28 + h)), (0, 28))
        with Image.open(v7_results / "comparison" / name) as original:
            canvas.paste(original.crop((3 * w, 26, 4 * w, 26 + h)), (3 * w, 28))
        for column, source in enumerate((e, c), 4):
            fused, _ = fuse_regions(b, source)
            colors = fusion_display_regions(b, source, fused)
            panel = region_overlay(display, colors)
            canvas.paste(panel.resize((w, h), Image.Resampling.NEAREST), (column * w, 28))

        draw = ImageDraw.Draw(canvas)
        titles = ("Input", "V6 B", "V6 E", "V7 C", "V6 B + V6 E", "V6 B + V7 C")
        for column, title in enumerate(titles):
            draw.text((column * w + 4, 2), title, fill="black")
        for column in (4, 5):
            draw.text((column * w + 4, 15), "B colors preserved", fill="black")
        temporary = output / (name + ".tmp")
        try:
            canvas.save(temporary, format="PNG")
            temporary.replace(output / name)
        finally:
            temporary.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, _ in enumerate(pool.map(render, sorted(names)), 1):
            if index % 100 == 0 or index == len(names):
                print(f"Rendered {index}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
