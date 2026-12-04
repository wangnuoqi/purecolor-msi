"""Infer full-image color groups and cleaned connected areas with Exp-C."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from model import RegionColorNet, clean_large_regions, predict_color_groups
from comparison import paired_display, render_comparison


@torch.inference_mode()
def run(args):
    payload = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != "exp_c_context_regions_v1":
        raise ValueError("Expected Exp-C region checkpoint")
    config = checkpoint["config"]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = RegionColorNet(config["embedding_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    paths = sorted(path for path in args.input.iterdir()
                   if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No images in {args.input}")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    for directory in ("color_groups", "raw_regions", "clean_regions", "selected_masks", "comparison"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    (output / "checkpoint.pt").write_bytes(payload)
    records = []
    for path in tqdm(paths, desc="Exp-C inference"):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        h, w = rgb.shape[:2]
        if h < 8 or w < 8 or h % 8 or w % 8:
            raise ValueError(f"Input dimensions must be multiples of 8: {path} ({w}x{h})")
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255.
        prediction = model(tensor)
        groups, raw = predict_color_groups(model, prediction, args.edge_threshold,
                                            args.same_threshold, config["min_region_area"])
        clean = clean_large_regions(groups, args.area_percent / 100., args.opening_size)
        Image.fromarray(groups.astype(np.uint16)).save(output / "color_groups" / f"{path.stem}.png")
        Image.fromarray(raw.astype(np.uint16)).save(output / "raw_regions" / f"{path.stem}.png")
        Image.fromarray(clean.astype(np.uint16)).save(output / "clean_regions" / f"{path.stem}.png")
        Image.fromarray(((clean > 0) * 255).astype(np.uint8)).save(
            output / "selected_masks" / f"{path.stem}.png")
        display = paired_display(path, args.display_dir)
        render_comparison(display, clean).save(output / "comparison" / f"{path.stem}.png")
        records.append({"sample": path.name, "color_groups": int(len(np.unique(groups[groups > 0]))),
                        "raw_regions": int(len(np.unique(raw))),
                        "selected_regions": int(clean.max()),
                        "selected_pixels": int((clean > 0).sum())})
    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=root / "runs/exp-c-addv4/best.pt")
    parser.add_argument("--input", type=Path, default=root / "../../../data/v1_addv4/generated_full/images_norm_srgb")
    parser.add_argument("--display-dir", type=Path,
                        help="Folder of paired JPGs; defaults to using the input image as display")
    parser.add_argument("--output", type=Path, default=root / "results/addv4")
    parser.add_argument("--device")
    parser.add_argument("--edge-threshold", type=float, default=.5)
    parser.add_argument("--same-threshold", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 < args.edge_threshold < 1 or not 0 < args.same_threshold < 1:
        parser.error("Thresholds must lie in (0,1)")
    if not 0 < args.area_percent <= 100 or args.opening_size < 1 or args.opening_size % 2 != 1:
        parser.error("Invalid area percent or opening size")
    run(args)


if __name__ == "__main__":
    main()
