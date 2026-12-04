"""Render paired V3 JPG, V6 Exp-A, and V6 Exp-B comparisons."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v5" / "exp_b"))
sys.path.insert(0, str(ROOT.parent / "v5" / "exp_C"))
sys.path.insert(0, str(ROOT.parent / "v5" / "common"))
from infer_exp_b_full import infer_full_groups
from uv_residual import ARCHITECTURE as A_ARCHITECTURE, UVResidualMLP, pixel_uv
from model import clean_large_regions
from comparison import paired_display, render_comparison
from exp_b.model import ARCHITECTURE as B_ARCHITECTURE, ContextUVRelation


def render_triptych(base: np.ndarray, a: np.ndarray, b: np.ndarray,
                    alpha: float = .45) -> Image.Image:
    if base.ndim != 3 or base.shape[2] != 3 or a.shape != base.shape[:2] or b.shape != a.shape:
        raise ValueError("JPG and region maps must have matching H,W dimensions")
    h, w = a.shape
    canvas = Image.new("RGB", (3 * w, h + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(("JPG", "Exp-A", "Exp-B")):
        draw.text((index * w + 2, 4), title, fill="black")
    canvas.paste(Image.fromarray(base), (0, 22))
    for index, regions in enumerate((a, b), 1):
        paired = render_comparison(base, regions, alpha, "")
        canvas.paste(paired.crop((w, 22, 2 * w, h + 22)), (index * w, 22))
    return canvas


def load_model(path: Path, expected_architecture: str, experiment: str,
               model_class, device: torch.device):
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if (checkpoint.get("architecture") != expected_architecture or
            checkpoint.get("experiment") != experiment):
        raise ValueError(f"Unexpected checkpoint for {experiment}: {path}")
    config = checkpoint["config"]
    if config["input_color_space"] != "srgb":
        raise ValueError(f"Expected sRGB input for {experiment}")
    model = model_class(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    return model.to(device).eval(), {
        "checkpoint": str(path.resolve()), "epoch": checkpoint["epoch"],
        "sha256": hashlib.sha256(payload).hexdigest()}


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; inference requires a visible GPU")
    a_model, a_info = load_model(args.a_checkpoint, A_ARCHITECTURE, "exp-a",
                                 UVResidualMLP, device)
    b_model, b_info = load_model(args.b_checkpoint, B_ARCHITECTURE, "exp-b",
                                 ContextUVRelation, device)
    paths = sorted(args.input.glob("*.png"))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No PNGs found in {args.input}")
    missing = [path.name for path in paths
               if not (args.display_dir / f"{path.stem}.jpg").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing paired JPGs: {missing[:5]} ({len(missing)} total)")
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True)
    for path in tqdm(paths, desc=f"V6 A/B epochs {a_info['epoch']}/{b_info['epoch']}", unit="image"):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        display = paired_display(path, args.display_dir)
        if display.shape != rgb.shape:
            raise ValueError(f"JPG/input size mismatch: {path.name}")
        features = pixel_uv(torch.from_numpy(rgb).permute(2, 0, 1)[None]
                            .float().to(device) / 255, "srgb")
        a_groups = infer_full_groups(a_model, features, args.chunk, args.same_probability)
        b_groups = infer_full_groups(b_model, features, args.chunk, args.same_probability)
        a_regions = clean_large_regions(a_groups, args.area_percent / 100, args.opening_size)
        b_regions = clean_large_regions(b_groups, args.area_percent / 100, args.opening_size)
        render_triptych(display, a_regions, b_regions, args.alpha).save(
            comparison / f"{path.stem}.png")
    (args.output / "summary.json").write_text(json.dumps({
        "a": a_info, "b": b_info, "input": str(args.input.resolve()),
        "display": str(args.display_dir.resolve()), "images": len(paths),
        "device": str(device), "same_probability": args.same_probability,
        "area_percent": args.area_percent, "opening_size": args.opening_size,
        "alpha": args.alpha}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-checkpoint", type=Path,
                        default=ROOT / "exp_a/runs/exp-a-addv6-id-sampled/best.pt")
    parser.add_argument("--b-checkpoint", type=Path,
                        default=ROOT / "exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt")
    parser.add_argument("--input", type=Path, default=ROOT / "../../data/v3/norm_srgb_v2")
    parser.add_argument("--display-dir", type=Path, default=ROOT / "../../data/v3/jpg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v3_norm_srgb_v2_ab_triptych_snapshot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=.45)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100 or
            args.opening_size < 1 or args.opening_size % 2 != 1 or
            not 0 <= args.alpha <= 1 or args.chunk < 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid inference settings")
    run(args)


if __name__ == "__main__":
    main()
