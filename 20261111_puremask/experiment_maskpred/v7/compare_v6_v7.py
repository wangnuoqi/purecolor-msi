"""Compare V7 Exp-B/Exp-C outputs with the selected V6 Exp-B/Exp-E masks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
PUREMASK = ROOT.parent.parent
V5 = PUREMASK / "experiment_maskpred/v5"
V6 = PUREMASK / "experiment_maskpred/v6"
EXP_A = ROOT / "exp_a"
V6_MAPS = EXP_A / "results/v6_exact_maps"
V6_TRIPTYCH = V6 / "results/v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych"
RAW_INPUT = PUREMASK / "data/v3/norm_srgb_v2"
FILTERED_INPUT = PUREMASK / "data/v3/norm_srgb_v2_bilateral_filtered"
DISPLAY = PUREMASK / "data/v3/jpg"
V7_B_CHECKPOINT = ROOT / "exp_b/runs/exp-b-5x5-parallel/best.pt"
V7_C_CHECKPOINT = ROOT / "exp_c/runs/exp-c-1x1-bilateral-workers8/best.pt"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V5 / "common"))
sys.path.insert(0, str(V5 / "exp_b"))
sys.path.insert(0, str(V5 / "exp_C"))
from infer_exp_b_full import infer_full_groups
from uv_residual import pixel_uv
from exp_a.preview import region_overlay
from exp_b.model import (ARCHITECTURE as B_ARCHITECTURE,
                         ContextUVRelation as BModel)
from exp_c.model import ARCHITECTURE as C_ARCHITECTURE, UVRelation as CModel

_clean_spec = importlib.util.spec_from_file_location(
    "v5_exp_c_model", V5 / "exp_C/model.py")
_clean_module = importlib.util.module_from_spec(_clean_spec)
_clean_spec.loader.exec_module(_clean_module)
clean_large_regions = _clean_module.clean_large_regions

_B_MODEL = None
_C_MODEL = None
_ARGS = None
_DEVICE = torch.device("cpu")


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def load_checkpoint(path: Path, architecture: str, model_class,
                    device: torch.device = torch.device("cpu")):
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu",
                            weights_only=False)
    if checkpoint.get("architecture") != architecture or checkpoint.get("experiment") not in ("exp-b", "exp-c"):
        raise ValueError(f"Unexpected checkpoint architecture: {path}")
    config = checkpoint["config"]
    model = model_class(config["embedding_dim"], config["hidden"])
    model.load_state_dict(checkpoint["uv_model"])
    model.to(device).eval()
    return model, {
        "path": str(path.resolve()),
        "epoch": checkpoint["epoch"],
        "architecture": checkpoint["architecture"],
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def discover_samples(limit: int | None = None) -> list[str]:
    source_info = json.loads((V6_TRIPTYCH / "summary.json").read_text())
    maps_info = json.loads((V6_MAPS / "summary.json").read_text())
    if (source_info["images"] != 834 or maps_info["images"] != 834 or
            Path(maps_info["source_triptych"]).resolve() !=
            (V6_TRIPTYCH / "comparison").resolve()):
        raise ValueError("V6 comparison or exact region maps do not match the selected 834-image baseline")
    sets = [
        {path.stem for path in RAW_INPUT.glob("*.png")},
        {path.stem for path in FILTERED_INPUT.glob("*.png")},
        {path.stem for path in (V6_MAPS / "b_region_ids").glob("*.png")},
        {path.stem for path in (V6_MAPS / "e_region_ids").glob("*.png")},
        {path.stem for path in (V6_TRIPTYCH / "comparison").glob("*.png")},
    ]
    if not sets[0] or any(names != sets[0] for names in sets[1:]):
        raise ValueError("Raw, filtered, V6 B/E maps, and V6 triptych image sets must match")
    names = sorted(sets[0])
    if len(names) != 834:
        raise ValueError(f"Expected 834 V3 samples, found {len(names)}")
    for name in names:
        if not (DISPLAY / f"{name}.jpg").is_file():
            raise FileNotFoundError(DISPLAY / f"{name}.jpg")
    return names[:limit] if limit is not None else names


def render_four_panel(display: np.ndarray, maps: list[np.ndarray], scale: int = 3) -> Image.Image:
    if len(maps) != 4 or any(mask.shape != display.shape[:2] for mask in maps):
        raise ValueError("Expected four region maps matching the display image")
    titles = ("V6 B | raw", "V6 E | bilateral", "V7 B | raw", "V7 C | bilateral")
    height, width = display.shape[:2]
    canvas = Image.new("RGB", (4 * width * scale, height * scale + 26), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, regions) in enumerate(zip(titles, maps)):
        x = index * width * scale
        draw.text((x + 4, 5), title, fill="black")
        panel = region_overlay(display, regions)
        canvas.paste(panel.resize((width * scale, height * scale),
                                  Image.Resampling.NEAREST), (x, 26))
    return canvas


def partition_samples(names: list[str], rank: int, world_size: int) -> list[str]:
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid rank or world size")
    return names[rank::world_size]


def init_worker(b_checkpoint: str, c_checkpoint: str, threads: int,
                chunk: int, same_probability: float, area_percent: float,
                opening_size: int, device: torch.device) -> None:
    global _B_MODEL, _C_MODEL, _ARGS, _DEVICE
    _DEVICE = device
    torch.set_num_threads(threads)
    _B_MODEL, _ = load_checkpoint(Path(b_checkpoint), B_ARCHITECTURE, BModel, device)
    _C_MODEL, _ = load_checkpoint(Path(c_checkpoint), C_ARCHITECTURE, CModel, device)
    _ARGS = (chunk, same_probability, area_percent, opening_size)


@torch.inference_mode()
def process_one(stem: str, output: str) -> dict:
    if _B_MODEL is None or _C_MODEL is None or _ARGS is None:
        raise RuntimeError("Comparison worker was not initialized")
    chunk, same_probability, area_percent, opening_size = _ARGS
    raw = read_rgb(RAW_INPUT / f"{stem}.png")
    filtered = read_rgb(FILTERED_INPUT / f"{stem}.png")
    display = read_rgb(DISPLAY / f"{stem}.jpg")
    b_v6 = np.asarray(Image.open(V6_MAPS / "b_region_ids" / f"{stem}.png"),
                      dtype=np.int32)
    e_v6 = np.asarray(Image.open(V6_MAPS / "e_region_ids" / f"{stem}.png"),
                      dtype=np.int32)
    if raw.shape != filtered.shape or raw.shape != display.shape or b_v6.shape != raw.shape[:2] or e_v6.shape != raw.shape[:2]:
        raise ValueError(f"Input/display/region-map sizes differ for {stem}")

    b_tensor = torch.from_numpy(raw).permute(2, 0, 1)[None].float().to(_DEVICE) / 255
    c_tensor = torch.from_numpy(filtered).permute(2, 0, 1)[None].float().to(_DEVICE) / 255
    b_groups = infer_full_groups(_B_MODEL, pixel_uv(b_tensor, "srgb"),
                                 chunk, same_probability)
    c_groups = infer_full_groups(_C_MODEL, pixel_uv(c_tensor, "srgb"),
                                 chunk, same_probability)
    b_v7 = clean_large_regions(b_groups, area_percent / 100, opening_size)
    c_v7 = clean_large_regions(c_groups, area_percent / 100, opening_size)
    panel = render_four_panel(display, [b_v6, e_v6, b_v7, c_v7])
    out = Path(output)
    panel.save(out / "comparison" / f"{stem}.png")
    for folder, regions in (("v7_b_region_ids", b_v7),
                            ("v7_c_region_ids", c_v7)):
        Image.fromarray(regions.astype(np.uint16)).save(
            out / folder / f"{stem}.png")
    record = {
        "sample": stem,
        "image_pixels": int(raw.shape[0] * raw.shape[1]),
        "v6_b_pixels": int((b_v6 > 0).sum()),
        "v6_e_pixels": int((e_v6 > 0).sum()),
        "v7_b_pixels": int((b_v7 > 0).sum()),
        "v7_c_pixels": int((c_v7 > 0).sum()),
        "v6_b_regions": int(b_v6.max()),
        "v6_e_regions": int(e_v6.max()),
        "v7_b_regions": int(b_v7.max()),
        "v7_c_regions": int(c_v7.max()),
    }
    (out / "records" / f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(args) -> None:
    names = discover_samples(args.limit)
    if args.workers < 1 or args.chunk < 1:
        raise ValueError("workers and chunk must be positive")
    if not 0 < args.same_probability < 1 or not 0 < args.area_percent <= 100:
        raise ValueError("Invalid threshold settings")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        import torch.distributed as dist
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.device_count() != world_size:
            raise RuntimeError(f"Expected {world_size} visible GPUs, got {torch.cuda.device_count()}")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        # In WSL, is_available() may be false even when a rank can initialize
        # its assigned CUDA context. Probe the actual rank-local context instead.
        try:
            torch.empty(1, device=device)
        except RuntimeError as exc:
            raise RuntimeError(f"CUDA context initialization failed on rank {rank}, "
                               f"device {device}: {exc}") from exc
        dist.init_process_group("nccl")
    else:
        import torch.distributed as dist
        world_size, rank = 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    threads_per_rank = max(1, math.ceil(args.workers / world_size))
    if args.workers < world_size:
        raise ValueError("workers must be at least the number of GPU ranks")
    output = args.output.resolve()
    b_model, b_info = load_checkpoint(args.b_checkpoint, B_ARCHITECTURE, BModel)
    c_model, c_info = load_checkpoint(args.c_checkpoint, C_ARCHITECTURE, CModel)
    if b_info["epoch"] != 91 or c_info["epoch"] != 98:
        raise ValueError(f"Expected selected best checkpoints B@91 and C@98; got B@{b_info['epoch']} C@{c_info['epoch']}")
    # Workers load their own CPU copies. Drop the parent copies before forking them.
    del b_model, c_model
    settings = {
        "images": len(names),
        "columns": ["V6 B | raw", "V6 E | bilateral",
                    "V7 B | raw", "V7 C | bilateral"],
        "v6_reference": str(V6_TRIPTYCH.resolve()),
        "v6_region_maps": str(V6_MAPS.resolve()),
        "v7_b_checkpoint": b_info,
        "v7_c_checkpoint": c_info,
        "postprocess": {"same_probability": args.same_probability,
                        "opening_size": args.opening_size,
                        "minimum_component_area_percent": args.area_percent},
        "workers": args.workers,
        "gpu_ranks": world_size,
        "cpu_threads_per_rank": threads_per_rank,
        "samples": names,
    }
    run_info = output / "run.json"
    if rank == 0:
        if output.exists() and not args.resume:
            raise FileExistsError(f"Output exists: {output}; choose another path or pass --resume")
        output.mkdir(parents=True, exist_ok=True)
        for folder in ("comparison", "v7_b_region_ids", "v7_c_region_ids", "records"):
            (output / folder).mkdir(exist_ok=True)
        if run_info.is_file() and json.loads(run_info.read_text()) != settings:
            raise ValueError("Resume settings differ from existing comparison run")
        if not run_info.is_file():
            run_info.write_text(json.dumps(settings, indent=2) + "\n")
    if distributed:
        dist.barrier()

    init_worker(str(args.b_checkpoint.resolve()), str(args.c_checkpoint.resolve()),
                threads_per_rank, args.chunk, args.same_probability,
                args.area_percent, args.opening_size, device)
    assigned = partition_samples(names, rank, world_size)
    start = time.monotonic()
    for index, stem in enumerate(assigned, 1):
        paths = [output / "comparison" / f"{stem}.png",
                 output / "v7_b_region_ids" / f"{stem}.png",
                 output / "v7_c_region_ids" / f"{stem}.png",
                 output / "records" / f"{stem}.json"]
        if args.resume and all(path.is_file() for path in paths):
            continue
        process_one(stem, str(output))
        if index % 25 == 0 or index == len(assigned):
            print(f"GPU rank {rank}: processed {index}/{len(assigned)} in "
                  f"{time.monotonic() - start:.1f}s", flush=True)
    if distributed:
        dist.barrier()
    if rank == 0:
        records = [json.loads((output / "records" / f"{stem}.json").read_text()) for stem in names]
        with (output / "per_image.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary = {"images": len(records), "workers": args.workers,
                   "gpu_ranks": world_size,
                   "mean_mask_area_percent": {
                       prefix: float(np.mean([100 * row[f"{prefix}_pixels"] / row["image_pixels"] for row in records]))
                       for prefix in ("v6_b", "v6_e", "v7_b", "v7_c")},
                   "run": str(run_info.resolve()), "columns": settings["columns"]}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-checkpoint", type=Path, default=V7_B_CHECKPOINT)
    parser.add_argument("--c-checkpoint", type=Path, default=V7_C_CHECKPOINT)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/v6_b_e_v7_b_c_comparison")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--same-probability", type=float, default=.5)
    parser.add_argument("--area-percent", type=float, default=10.)
    parser.add_argument("--opening-size", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
