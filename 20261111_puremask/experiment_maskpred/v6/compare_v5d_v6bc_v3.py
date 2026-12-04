"""Compare V5 D and V6 B/C inference on V3 inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from compare_ab_v3 import load_model
from common.features import pixel_uv_luminance
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation
from exp_c.model import ARCHITECTURE as C_ARCHITECTURE, UVLuminanceRelation

from compare_ab_v3 import clean_large_regions, infer_full_groups, pixel_uv, render_comparison
from compare_ab_v3 import A_ARCHITECTURE, UVResidualMLP

ROOT = Path(__file__).resolve().parent


class PairedImages(Dataset):
    def __init__(self, input_dir: Path, display_dir: Path):
        self.paths = sorted(input_dir.glob("*.png"))
        self.display_dir = display_dir

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(self.display_dir / f"{path.stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if rgb.shape != display.shape:
            raise ValueError(f"JPG/input size mismatch: {path.name}")
        return path.name, rgb, display


def one_image(batch):
    return batch[0]


def overlay(base, regions, alpha):
    height, width = regions.shape
    paired = render_comparison(base, regions, alpha, "")
    return paired.crop((width, 22, 2 * width, height + 22))


@torch.inference_mode()
def run(args):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; set CUDA_VISIBLE_DEVICES to a usable GPU")
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"Output exists: {args.output}")
    if args.resume and not (args.output / "comparison").is_dir():
        raise FileNotFoundError(f"No comparison directory to resume: {args.output}")
    dataset = PairedImages(args.input, args.display_dir)
    if not len(dataset):
        raise ValueError(f"No PNG inputs in {args.input}")
    missing = [path.name for path in dataset.paths if not
               (args.display_dir / f"{path.stem}.jpg").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing JPG for {missing[:5]}")
    v5_model, v5_info = load_model(args.v5_checkpoint, A_ARCHITECTURE, "exp-d",
                                   UVResidualMLP, device)
    b_model, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                                 ContextUVRelation, device)
    c_model, c_info = load_model(args.c_checkpoint, C_ARCHITECTURE, "exp-c",
                                 UVLuminanceRelation, device)
    run_info = {"v5_d": v5_info, "v6_b": b_info, "v6_c": c_info,
                "input": str(args.input.resolve()), "display": str(args.display_dir.resolve()),
                "images": len(dataset), "workers": args.workers, "device": str(device),
                "same_probability": args.same_probability, "area_percent": args.area_percent,
                "opening_size": args.opening_size, "alpha": args.alpha}
    run_info_path = args.output / "run.json"
    if args.resume and run_info_path.is_file():
        if json.loads(run_info_path.read_text()) != run_info:
            raise ValueError("Resume settings or checkpoint hashes changed")
    else:
        run_info_path.parent.mkdir(parents=True, exist_ok=True)
        run_info_path.write_text(json.dumps(run_info, indent=2) + "\n")
    comparison_dir = args.output / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=args.resume)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers,
                        collate_fn=one_image, shuffle=False, persistent_workers=args.workers > 0)
    produced = 0
    for filename, rgb, display in tqdm(loader, desc="V5 D / V6 B / V6 C", unit="image"):
        if args.resume and (comparison_dir / filename).is_file():
            continue
        if args.max_new is not None and produced >= args.max_new:
            break
        height, width = rgb.shape[:2]
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255
        b_features = pixel_uv(x, "srgb")
        c_features = pixel_uv_luminance(x, "srgb")
        v5_groups = infer_full_groups(v5_model, b_features, args.chunk, args.same_probability)
        b_groups = infer_full_groups(b_model, b_features, args.chunk, args.same_probability)
        c_groups = infer_full_groups(c_model, c_features, args.chunk, args.same_probability)
        v5_regions = clean_large_regions(v5_groups, args.area_percent / 100, args.opening_size)
        b_regions = clean_large_regions(b_groups, args.area_percent / 100, args.opening_size)
        c_regions = clean_large_regions(c_groups, args.area_percent / 100, args.opening_size)
        canvas = Image.new("RGB", (4 * width, height + 22), "white")
        draw = ImageDraw.Draw(canvas)
        for index, title in enumerate(("JPG", "V5 D", "V6 B", "V6 C")):
            draw.text((index * width + 2, 4), title, fill="black")
        canvas.paste(Image.fromarray(display), (0, 22))
        for index, regions in enumerate((v5_regions, b_regions, c_regions), 1):
            canvas.paste(overlay(display, regions, args.alpha), (index * width, 22))
        canvas.save(comparison_dir / filename)
        produced += 1
    if sum((comparison_dir / path.name).is_file() for path in dataset.paths) == len(dataset):
        (args.output / "summary.json").write_text(json.dumps(run_info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path, default=ROOT / "../../data/v3/jpg")
    parser.add_argument("--v5-checkpoint", type=Path, default=ROOT / "../v5/exp_d/runs/exp-d-addv4-id-sampled/best.pt")
    parser.add_argument("--b-checkpoint", type=Path, default=ROOT / "exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt")
    parser.add_argument("--c-checkpoint", type=Path, default=ROOT / "exp_c/runs/exp-c-addv6-uv-luminance-3x3-only/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "results/v3_norm_srgb_v2_v5d_v6bc_four_panel")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    args = parser.parse_args()
    if (args.workers < 0 or args.chunk < 1 or
            args.max_new is not None and args.max_new < 1 or
            not 0 < args.same_probability < 1 or
            not 0 < args.area_percent <= 100 or args.opening_size < 1 or
            args.opening_size % 2 != 1 or not 0 <= args.alpha <= 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
