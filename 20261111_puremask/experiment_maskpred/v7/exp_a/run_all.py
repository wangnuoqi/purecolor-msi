"""Run the V7 Exp-A geometric fusion on the selected V6 comparison set."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
sys.path.insert(0, str(V7))

from evaluate_be_cases import (B_ARCHITECTURE, E_ARCHITECTURE, ContextUVRelation,
                               RegionContextUVRelation, clean_large_regions,
                               infer_full_groups, load_model, pixel_uv, read_rgb)
from exp_a.preview import DROP_FRACTION, MIN_ADDITION_FRACTION, save_fusion

_B_MODEL = None
_E_MODEL = None


def discover_cases(b_input: Path, e_input: Path, triptych: Path) -> list[Path]:
    paths = sorted(b_input.glob("*.png"))
    names = {path.name for path in paths}
    if not names or names != {path.name for path in e_input.glob("*.png")} or \
            names != {path.name for path in triptych.glob("*.png")}:
        raise ValueError("B input, E input, and V6 triptych file sets must match")
    return paths


def infer_regions(model, rgb: np.ndarray, chunk: int) -> np.ndarray:
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    features = pixel_uv(tensor, "srgb")
    groups = infer_full_groups(model, features, chunk, .5)
    return clean_large_regions(groups, .1, 5)


def init_worker(b_checkpoint: str, e_checkpoint: str, threads: int) -> None:
    global _B_MODEL, _E_MODEL
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    _B_MODEL, _ = load_model(Path(b_checkpoint), B_ARCHITECTURE, "exp-b",
                            ContextUVRelation, device)
    _E_MODEL, _ = load_model(Path(e_checkpoint), E_ARCHITECTURE, "exp-e",
                            RegionContextUVRelation, device)


@torch.inference_mode()
def process_one(path: Path, e_input: Path, display_dir: Path, triptych: Path,
                output: Path, chunk: int) -> str:
    if _B_MODEL is None or _E_MODEL is None:
        raise RuntimeError("Worker models are not initialized")
    stem = path.stem
    b = infer_regions(_B_MODEL, read_rgb(path), chunk)
    e = infer_regions(_E_MODEL, read_rgb(e_input / path.name), chunk)
    record = save_fusion(
        triptych / path.name, display_dir / f"{stem}.jpg",
        output / "comparison" / f"{stem}.png", b, e,
        region_path=output / "fused_region_ids" / f"{stem}.png",
        mask_path=output / "masks" / f"{stem}.png",
    )
    for side, regions in (("b", b), ("e", e)):
        Image.fromarray(regions.astype(np.uint16)).save(
            output / f"{side}_region_ids" / f"{stem}.png")
    record["sample"] = stem
    (output / "records" / f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n")
    return stem


@torch.inference_mode()
def run(args) -> None:
    v6 = V7.parent / "v6"
    source = v6 / "results/v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych"
    protocol = json.loads((source / "summary.json").read_text())
    if (protocol["exp_b"]["epoch"] != 50 or protocol["exp_e"]["epoch"] != 85 or
            protocol["opening_size"] != 5 or protocol["area_percent"] != 10 or
            protocol["same_probability"] != .5):
        raise ValueError("V6 source protocol differs from the selected final comparison")
    b_input = Path(protocol["b_input"])
    e_input = Path(protocol["e_input"])
    display_dir = Path(protocol["display"])
    triptych = source / "comparison"
    paths = discover_cases(b_input, e_input, triptych)
    if len(paths) != protocol["images"]:
        raise ValueError("V6 source comparison count differs from its metadata")
    if args.samples:
        requested = set(args.samples)
        paths = [path for path in paths if path.stem in requested]
        if len(paths) != len(requested):
            raise ValueError("Some requested samples are missing from the V6 comparison")

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    b_model, b_info = load_model(Path(protocol["exp_b"]["checkpoint"]),
                                 B_ARCHITECTURE, "exp-b", ContextUVRelation, device)
    e_model, e_info = load_model(Path(protocol["exp_e"]["checkpoint"]),
                                 E_ARCHITECTURE, "exp-e", RegionContextUVRelation, device)
    if (b_info["sha256"] != protocol["exp_b"]["sha256"] or
            e_info["sha256"] != protocol["exp_e"]["sha256"]):
        raise ValueError("Checkpoint hashes differ from the V6 comparison")

    run_info = {
        "requires_source_overlap": True,
        "addition_area": "per_source_region",
        "display_colors": "preserve_b_colors_and_use_overlap_ratio_for_additions",
        "source_comparison": str(source.resolve()),
        "b_checkpoint": b_info,
        "e_checkpoint": e_info,
        "postprocess": "per-color 4-connected components, 5x5 opening, area >=10%",
        "same_probability": .5,
        "drop_addition_fraction_of_image": DROP_FRACTION,
        "min_addition_fraction_of_image": MIN_ADDITION_FRACTION,
        "samples": [path.stem for path in paths],
    }
    args.output.mkdir(parents=True, exist_ok=args.resume)
    run_path = args.output / "run.json"
    if run_path.is_file():
        if json.loads(run_path.read_text()) != run_info:
            raise ValueError("Resume settings differ from the existing run")
    else:
        run_path.write_text(json.dumps(run_info, indent=2) + "\n")
    for folder in ("comparison", "b_region_ids", "e_region_ids",
                   "fused_region_ids", "masks", "records"):
        (args.output / folder).mkdir(exist_ok=args.resume)

    pending = []
    for path in paths:
        stem = path.stem
        outputs = (
            args.output / "comparison" / f"{stem}.png",
            args.output / "b_region_ids" / f"{stem}.png",
            args.output / "e_region_ids" / f"{stem}.png",
            args.output / "fused_region_ids" / f"{stem}.png",
            args.output / "masks" / f"{stem}.png",
            args.output / "records" / f"{stem}.json",
        )
        if args.resume and all(output.is_file() for output in outputs):
            continue
        pending.append(path)

    start = time.monotonic()
    if args.workers == 1:
        global _B_MODEL, _E_MODEL
        _B_MODEL, _E_MODEL = b_model, e_model
        for index, path in enumerate(pending, 1):
            process_one(path, e_input, display_dir, triptych, args.output,
                        args.chunk)
            if index % 25 == 0 or index == len(pending):
                print(f"Processed {index}/{len(pending)} in "
                      f"{time.monotonic() - start:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(
                max_workers=args.workers, initializer=init_worker,
                initargs=(str(protocol["exp_b"]["checkpoint"]),
                          str(protocol["exp_e"]["checkpoint"]), args.threads)) as pool:
            futures = [pool.submit(process_one, path, e_input, display_dir,
                                   triptych, args.output, args.chunk)
                       for path in pending]
            for index, future in enumerate(as_completed(futures), 1):
                future.result()
                if index % 25 == 0 or index == len(pending):
                    print(f"Processed {index}/{len(pending)} in "
                          f"{time.monotonic() - start:.1f}s", flush=True)

    records = [json.loads((args.output / "records" / f"{path.stem}.json").read_text())
               for path in paths]
    summary = {
        "images": len(records),
        "total_b_pixels": sum(row["b_pixels"] for row in records),
        "total_e_pixels": sum(row["e_pixels"] for row in records),
        "total_dropped_pixels": sum(row["dropped_pixels"] for row in records),
        "total_added_pixels": sum(row["added_pixels"] for row in records),
        "total_fused_pixels": sum(row["fused_pixels"] for row in records),
        "images_with_additions": sum(row["added_pixels"] > 0 for row in records),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/all_834_preview_drop20_min5")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples", nargs="*", default=[])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.chunk < 1 or args.threads < 1 or args.workers < 1:
        parser.error("Invalid fusion or inference setting")
    run(args)


if __name__ == "__main__":
    main()
