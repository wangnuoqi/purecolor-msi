"""Render Input, V6-B, V7-Exp-D, and V7-Exp-E four-panel comparisons."""
from __future__ import annotations

import argparse
import csv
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
EXPERIMENT = ROOT.parent
PUREMASK = EXPERIMENT.parent
DATA = PUREMASK / "data/v3"
RAW_INPUT = DATA / "norm_srgb_v2"
BILATERAL_INPUT = DATA / "norm_srgb_v2_bilateral_filtered"
V6_MAPS = ROOT / "exp_a/results/v6_exact_maps"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENT / "v5/common"))
from exp_a.preview import region_overlay
from exp_d.infer_exp_d import infer_groups as infer_d_groups
from exp_d.model import ARCHITECTURE as D_ARCHITECTURE, DualBranchRelation
from exp_e.infer_exp_e import infer_groups as infer_e_groups
from exp_e.model import ARCHITECTURE as E_ARCHITECTURE, FrozenGateRelation

import importlib.util

_clean_spec = importlib.util.spec_from_file_location(
    "v5_exp_c_clean", EXPERIMENT / "v5/exp_C/model.py")
_clean_module = importlib.util.module_from_spec(_clean_spec)
assert _clean_spec.loader is not None
_clean_spec.loader.exec_module(_clean_module)
clean_large_regions = _clean_module.clean_large_regions


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def load_checkpoint(path: Path, architecture: str, experiment: str, model_class,
                    device: torch.device):
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu",
                            weights_only=False)
    if (checkpoint.get("architecture") != architecture or
            checkpoint.get("experiment") != experiment):
        raise ValueError(f"Unexpected {experiment} checkpoint: {path}")
    config = checkpoint["config"]
    model = model_class(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    model.to(device).eval()
    info = {
        "path": str(path.resolve()),
        "epoch": checkpoint["epoch"],
        "architecture": checkpoint["architecture"],
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return model, info


def discover_samples(limit: int | None) -> list[str]:
    raw = {path.stem for path in RAW_INPUT.glob("*.png")}
    bilateral = {path.stem for path in BILATERAL_INPUT.glob("*.png")}
    v6 = {path.stem for path in (V6_MAPS / "b_region_ids").glob("*.png")}
    if not raw or len(raw) != 834:
        raise ValueError(f"Expected 834 raw inputs, found {len(raw)}")
    if bilateral != raw or v6 != raw:
        raise ValueError("Raw, bilateral, and V6-B sample sets do not match")
    names = sorted(raw)
    return names[:limit] if limit is not None else names


def render_four_panel(input_rgb: np.ndarray, maps: list[np.ndarray],
                      scale: int = 3) -> Image.Image:
    """Render the unmodified input followed by three region overlays."""
    if len(maps) != 3 or any(region.shape != input_rgb.shape[:2] for region in maps):
        raise ValueError("Expected three region maps matching the input")
    height, width = input_rgb.shape[:2]
    titles = ("Input", "V6 B", "V7 D", "V7 E")
    canvas = Image.new("RGB", (4 * width * scale, height * scale + 26), "white")
    draw = ImageDraw.Draw(canvas)
    input_panel = Image.fromarray(input_rgb).resize(
        (width * scale, height * scale), Image.Resampling.NEAREST)
    canvas.paste(input_panel, (0, 26))
    draw.text((4, 5), titles[0], fill="black")
    for index, (title, regions) in enumerate(zip(titles[1:], maps), 1):
        x = index * width * scale
        draw.text((x + 4, 5), title, fill="black")
        panel = region_overlay(input_rgb, regions)
        canvas.paste(panel.resize((width * scale, height * scale),
                                  Image.Resampling.NEAREST), (x, 26))
    return canvas


def run(args) -> None:
    names = discover_samples(args.limit)
    if args.start < 0 or args.start > len(names):
        raise ValueError("Invalid shard start")
    if args.stop is None:
        args.stop = len(names)
    if args.stop < args.start or args.stop > len(names):
        raise ValueError("Invalid shard stop")
    names = names[args.start:args.stop]
    if args.chunk < 1 or not 0 < args.same_probability < 1:
        raise ValueError("Invalid inference settings")
    if not 0 < args.area_percent <= 100 or args.opening_size < 1 or args.opening_size % 2 != 1:
        raise ValueError("Invalid postprocess settings")
    device = torch.device(args.device)
    d_model, d_info = load_checkpoint(
        args.d_checkpoint, D_ARCHITECTURE, "exp-d", DualBranchRelation, device)
    e_model, e_info = load_checkpoint(
        args.e_checkpoint, E_ARCHITECTURE, "exp-e", FrozenGateRelation, device)
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f"Output exists: {output}; pass --resume or choose another path")
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("comparison", "v6b_region_ids", "v7d_region_ids", "v7e_region_ids", "records"):
        (output / folder).mkdir(exist_ok=True)
    settings = {
        "images": len(names),
        "columns": ["Input", "V6 B", "V7 D", "V7 E"],
        "input": str(RAW_INPUT.resolve()),
        "bilateral_input": str(BILATERAL_INPUT.resolve()),
        "v6_maps": str(V6_MAPS.resolve()),
        "v7d_checkpoint": d_info,
        "v7e_checkpoint": e_info,
        "device": str(device),
        "chunk": args.chunk,
        "same_probability": args.same_probability,
        "opening_size": args.opening_size,
        "area_percent": args.area_percent,
        "samples": names,
    }
    run_path = output / "run.json"
    if run_path.is_file() and json.loads(run_path.read_text()) != settings:
        raise ValueError("Resume settings differ from existing run")
    if not run_path.is_file():
        run_path.write_text(json.dumps(settings, indent=2) + "\n")

    records = []
    for stem in tqdm(names, desc="Input / V6-B / V7-D / V7-E", unit="image"):
        paths = [
            output / "comparison" / f"{stem}.png",
            output / "v6b_region_ids" / f"{stem}.png",
            output / "v7d_region_ids" / f"{stem}.png",
            output / "v7e_region_ids" / f"{stem}.png",
            output / "records" / f"{stem}.json",
        ]
        if args.resume and all(path.is_file() for path in paths):
            records.append(json.loads(paths[-1].read_text()))
            continue
        input_rgb = read_rgb(RAW_INPUT / f"{stem}.png")
        bilateral_rgb = read_rgb(BILATERAL_INPUT / f"{stem}.png")
        v6b = np.asarray(Image.open(V6_MAPS / "b_region_ids" / f"{stem}.png"), dtype=np.int32)
        if bilateral_rgb.shape != input_rgb.shape or v6b.shape != input_rgb.shape[:2]:
            raise ValueError(f"Input/map size mismatch for {stem}")
        d_groups = infer_d_groups(d_model, input_rgb, bilateral_rgb, device,
                                   args.chunk, args.same_probability)
        e_groups = infer_e_groups(e_model, input_rgb, bilateral_rgb, device,
                                   args.chunk, args.same_probability)
        v7d = clean_large_regions(d_groups["fused"], args.area_percent / 100,
                                   args.opening_size)
        v7e = clean_large_regions(e_groups["fused"], args.area_percent / 100,
                                   args.opening_size)
        render_four_panel(input_rgb, [v6b, v7d, v7e], args.scale).save(paths[0])
        Image.fromarray(v6b.astype(np.uint16)).save(paths[1])
        Image.fromarray(v7d.astype(np.uint16)).save(paths[2])
        Image.fromarray(v7e.astype(np.uint16)).save(paths[3])
        record = {
            "sample": stem,
            "image_pixels": int(input_rgb.shape[0] * input_rgb.shape[1]),
            "v6b_pixels": int((v6b > 0).sum()),
            "v7d_pixels": int((v7d > 0).sum()),
            "v7e_pixels": int((v7e > 0).sum()),
            "v6b_regions": int(v6b.max()),
            "v7d_regions": int(v7d.max()),
            "v7e_regions": int(v7e.max()),
        }
        paths[4].write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)

    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        **settings,
        "mean_mask_area_percent": {
            key: float(np.mean([100 * row[key + "_pixels"] / row["image_pixels"]
                                for row in records]))
            for key in ("v6b", "v7d", "v7e")
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"images": len(records), "output": str(output),
                      "columns": summary["columns"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-checkpoint", type=Path,
                        default=ROOT / "exp_d/runs/exp-d-learned-v6b-v7c-fusion/best.pt")
    parser.add_argument("--e-checkpoint", type=Path,
                        default=ROOT / "exp_e/runs/exp-e-frozen-learned-gat/best.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/input_v6b_v7d_v7e_four_panel")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.start < 0 or args.stop is not None and args.stop < 0:
        parser.error("--start/--stop must be non-negative")
    if args.scale < 1:
        parser.error("--scale must be positive")
    run(args)


if __name__ == "__main__":
    main()
