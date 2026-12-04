"""Render matched Exp-B/raw and Exp-E/filtered V3 comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from compare_ab_v3 import clean_large_regions, infer_full_groups, load_model, pixel_uv
from compare_v5d_v6bc_v3 import overlay
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation
from exp_e.model import ARCHITECTURE as E_ARCHITECTURE, RegionContextUVRelation


ROOT = Path(__file__).resolve().parent


class InputPairs(Dataset):
    def __init__(self, paths: list[Path], e_input: Path, display_dir: Path):
        self.paths = paths
        self.e_input = e_input
        self.display_dir = display_dir

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            b_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(self.e_input / path.name) as image:
            e_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(self.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if b_rgb.shape != e_rgb.shape or display.shape != b_rgb.shape:
            raise ValueError(f"Input size mismatch: {path.name}")
        return path.name, b_rgb, e_rgb, display


def one_pair(batch):
    return batch[0]


def pair_panel(display: np.ndarray, regions: np.ndarray, title: str,
               scale: int) -> Image.Image:
    height, width = regions.shape
    canvas = Image.new("RGB", (2 * width * scale, height * scale + 28), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 8), "Original JPG", fill="black")
    draw.text((width * scale + 4, 8), title, fill="black")
    image = Image.fromarray(display).resize((width * scale, height * scale),
                                            Image.Resampling.NEAREST)
    prediction = overlay(display, regions, .45).resize(
        (width * scale, height * scale), Image.Resampling.NEAREST)
    canvas.paste(image, (0, 28))
    canvas.paste(prediction, (width * scale, 28))
    return canvas


@torch.inference_mode()
def run(args):
    paths = sorted(args.b_input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNG inputs in {args.b_input}")
    if args.output.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}")
    device = torch.device(args.device)
    b_model, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                                 ContextUVRelation, device)
    e_model, e_info = load_model(args.e_checkpoint, E_ARCHITECTURE, "exp-e",
                                 RegionContextUVRelation, device)
    folders = {
        "b": args.output / "exp_b" / "comparison",
        "e": args.output / "exp_e" / "comparison",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=args.resume or args.overwrite)
    pending = (paths if args.overwrite else
               [path for path in paths
                if not all((folder / path.name).is_file() for folder in folders.values())])
    dataset = InputPairs(pending, args.e_input, args.display_dir)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers,
                        collate_fn=one_pair, shuffle=False,
                        persistent_workers=args.workers > 0)
    metadata = {"images": len(paths), "exp_b": b_info, "exp_e": e_info,
                "b_input": str(args.b_input.resolve()),
                "e_input": str(args.e_input.resolve()),
                "display": str(args.display_dir.resolve()),
                "inference": "same full-image average-link relation clustering",
                "workers": args.workers,
                "opening_size": args.opening_size,
                "area_percent": args.area_percent,
                "same_probability": args.same_probability, "scale": args.scale}
    run_path = args.output / "run.json"
    if args.resume and not args.overwrite and run_path.is_file():
        if json.loads(run_path.read_text()) != metadata:
            raise ValueError("Resume settings or checkpoints changed")
    else:
        run_path.write_text(json.dumps(metadata, indent=2) + "\n")
    for filename, b_rgb, e_rgb, display in tqdm(
            loader, desc=f"V6 B raw / E filtered (workers={args.workers})", unit="image"):
        for model, rgb, folder, title in (
            (b_model, b_rgb, folders["b"], "Exp-B | unfiltered"),
            (e_model, e_rgb, folders["e"], "Exp-E | bilateral"),
        ):
            if (folder / filename).is_file():
                continue
            features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None]
                                .float().to(device) / 255, "srgb")
            groups = infer_full_groups(model, features, args.chunk,
                                       args.same_probability)
            regions = clean_large_regions(groups, args.area_percent / 100,
                                          args.opening_size)
            pair_panel(display, regions, title, args.scale).save(folder / filename)
    if all(all((folder / path.name).is_file() for folder in folders.values())
           for path in paths):
        (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-checkpoint", type=Path,
                        default=ROOT / "exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt")
    parser.add_argument("--e-checkpoint", type=Path,
                        default=ROOT / "exp_e/runs/exp-e-addv6-bilateral-exp-b/best.pt")
    parser.add_argument("--b-input", type=Path,
                        default=ROOT / "../../data/v3/norm_srgb_v2")
    parser.add_argument("--e-input", type=Path,
                        default=ROOT / "../../data/v3/norm_srgb_v2_bilateral_filtered")
    parser.add_argument("--display-dir", type=Path,
                        default=ROOT / "../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_exp_b_raw_exp_e_filtered")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute every image and replace existing outputs")
    args = parser.parse_args()
    if (args.chunk < 1 or args.scale < 1 or args.workers < 0 or
            not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid comparison settings")
    run(args)


if __name__ == "__main__":
    main()
