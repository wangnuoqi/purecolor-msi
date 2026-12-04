"""Compare the original input, V6 B, Exp-D fusion, and Exp-E gate."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from exp_a.preview import region_overlay
from exp_d.infer_exp_d import (ARCHITECTURE as D_ARCHITECTURE,
                               DualBranchRelation, infer_groups as infer_d,
                               clean_large_regions, read_rgb)
from exp_e.infer_exp_e import (ARCHITECTURE as E_ARCHITECTURE,
                               FrozenGateRelation, infer_groups as infer_e)

ROOT = Path(__file__).resolve().parent
PUREMASK = ROOT.parent.parent
V6_MAPS = ROOT / "exp_a/results/v6_exact_maps/b_region_ids"
RAW_INPUT = PUREMASK / "data/v3/norm_srgb_v2"
FILTERED_INPUT = PUREMASK / "data/v3/norm_srgb_v2_bilateral_filtered"
DISPLAY = PUREMASK / "data/v3/jpg"
DEFAULT_CASES = (
    "000086_IMG20251226160216", "000088_IMG20251226160221",
    "000749_IMG20251229163759", "000752_IMG20251229163808",
)


def load_model(path: Path, architecture: str, experiment: str, model_class,
               device: torch.device):
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu",
                            weights_only=False)
    if (checkpoint.get("architecture") != architecture or
            checkpoint.get("experiment") != experiment):
        raise ValueError(f"Unexpected checkpoint: {path}")
    config = checkpoint["config"]
    model = model_class(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    model.to(device).eval()
    return model, {"path": str(path.resolve()), "epoch": checkpoint["epoch"],
                   "sha256": hashlib.sha256(payload).hexdigest()}


def render_four_panel(display: np.ndarray, b: np.ndarray, d: np.ndarray,
                      e: np.ndarray, scale: int = 3) -> Image.Image:
    if any(regions.shape != display.shape[:2] for regions in (b, d, e)):
        raise ValueError("All region maps must match the input image")
    height, width = display.shape[:2]
    panel_width = width * scale
    canvas = Image.new("RGB", (4 * panel_width, height * scale + 26), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, regions) in enumerate((
            ("Input | original JPG", None), ("V6 B | raw", b),
            ("V7 D | learned fusion", d), ("V7 E | learned gate", e))):
        x = index * panel_width
        draw.text((x + 4, 5), title, fill="black")
        image = (Image.fromarray(display) if regions is None else
                 region_overlay(display, regions))
        canvas.paste(image.resize((panel_width, height * scale),
                                  Image.Resampling.NEAREST), (x, 26))
    return canvas


def run(args):
    if args.chunk < 1 or args.scale < 1 or args.workers < 1:
        raise ValueError("chunk, scale, and workers must be positive")
    if not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100:
        raise ValueError("Invalid thresholds")
    if args.opening_size < 1 or args.opening_size % 2 != 1:
        raise ValueError("opening size must be positive and odd")
    torch.set_num_threads(args.workers)
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world < 1 or not 0 <= rank < world:
        raise ValueError("Invalid distributed rank")
    if args.device.startswith("cuda") and world > 1:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device(args.device)
    d_model, d_info = load_model(args.d_checkpoint, D_ARCHITECTURE, "exp-d",
                                 DualBranchRelation, device)
    e_model, e_info = load_model(args.e_checkpoint, E_ARCHITECTURE, "exp-e",
                                 FrozenGateRelation, device)
    names = (sorted(path.stem for path in V6_MAPS.glob("*.png"))
             if args.all else list(dict.fromkeys(args.samples or DEFAULT_CASES)))
    if not names:
        raise ValueError("No samples selected")
    comparison = args.output / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    (args.output / "d_region_ids").mkdir(exist_ok=True)
    (args.output / "e_region_ids").mkdir(exist_ok=True)
    (args.output / "records").mkdir(exist_ok=True)
    records = []
    assigned = names[rank::world]
    for index, stem in enumerate(assigned, 1):
        record_path = args.output / "records" / f"{stem}.json"
        if (record_path.is_file() and (comparison / f"{stem}.png").is_file()
                and (args.output / "d_region_ids" / f"{stem}.png").is_file()
                and (args.output / "e_region_ids" / f"{stem}.png").is_file()):
            continue
        raw = read_rgb(RAW_INPUT / f"{stem}.png")
        filtered = read_rgb(FILTERED_INPUT / f"{stem}.png")
        display = read_rgb(DISPLAY / f"{stem}.jpg")
        with Image.open(V6_MAPS / f"{stem}.png") as image:
            b = np.asarray(image, dtype=np.int32).copy()
        if raw.shape != filtered.shape or raw.shape != display.shape or b.shape != raw.shape[:2]:
            raise ValueError(f"Unaligned inputs or V6 map: {stem}")
        d = infer_d(d_model, raw, filtered, device, args.chunk,
                    args.same_probability)["fused"]
        e = infer_e(e_model, raw, filtered, device, args.chunk,
                    args.same_probability)["fused"]
        d = clean_large_regions(d, args.area_percent / 100, args.opening_size)
        e = clean_large_regions(e, args.area_percent / 100, args.opening_size)
        render_four_panel(display, b, d, e, args.scale).save(
            comparison / f"{stem}.png")
        Image.fromarray(d.astype(np.uint16)).save(args.output / "d_region_ids" / f"{stem}.png")
        Image.fromarray(e.astype(np.uint16)).save(args.output / "e_region_ids" / f"{stem}.png")
        record = {"sample": stem, "v6_b_pixels": int((b > 0).sum()),
                  "v7_d_pixels": int((d > 0).sum()),
                  "v7_e_pixels": int((e > 0).sum())}
        record_path.write_text(json.dumps(record) + "\n")
        records.append(record)
        print(f"[rank {rank}: {index}/{len(assigned)}] {stem}", flush=True)
    if rank != 0:
        return
    if world > 1:
        import torch.distributed as dist
        # torchrun workers are independent; wait for their record files below.
        import time
        deadline = time.monotonic() + 3600
        while len(list((args.output / "records").glob("*.json"))) < len(names):
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for all comparison records")
            time.sleep(5)
    records = [json.loads((args.output / "records" / f"{stem}.json").read_text())
               for stem in names]
    summary = {"images": len(names), "columns": ["Input | original JPG",
               "V6 B | raw", "V7 D | learned fusion", "V7 E | learned gate"],
               "d_checkpoint": d_info, "e_checkpoint": e_info,
               "same_probability": args.same_probability,
               "opening_size": args.opening_size,
               "area_percent": args.area_percent, "records": records}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-checkpoint", type=Path,
                        default=ROOT / "exp_d/runs/exp-d-learned-v6b-v7c-fusion/best.pt")
    parser.add_argument("--e-checkpoint", type=Path,
                        default=ROOT / "exp_e/runs/exp-e-frozen-learned-gat/best.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v6_b_v7_d_e_four_panel_test")
    parser.add_argument("--samples", nargs="+", help="Sample stems; defaults to four review cases")
    parser.add_argument("--all", action="store_true", help="Render every V6 B sample")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4, help="CPU threads")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()
    if args.all and args.samples:
        parser.error("Choose --all or --samples")
    run(args)


if __name__ == "__main__":
    main()
