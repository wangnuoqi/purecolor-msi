"""Generate 64x48 pure-color components, mosaics and overlapping shapes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 64, 48
MASK_NAME = re.compile(r"(.+)__(?:r\d+|combined).*")
PNG_OPTIONS = [cv2.IMWRITE_PNG_COMPRESSION, 1]
AREA_BANDS = (("small", 0.15, 0.25), ("small_medium", 0.25, 0.40),
              ("medium", 0.40, 0.55), ("large", 0.55, 0.70),
              ("very_large", 0.70, 0.85))
AREA_BAND_WEIGHTS = (0.30, 0.25, 0.20, 0.15, 0.10)


def load_source(pair):
    mask_path, raw_path = pair
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot decode mask: {mask_path}")
    if not np.all(mask == 255):
        return None
    image = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit three-channel linear RAW PNG: {raw_path}")
    # Full-mask sources supply color statistics, not background texture.
    sampled = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    color = np.median(sampled.reshape(-1, 3), axis=0).astype(np.float32)
    return raw_path.stem, mask_path.name, color.reshape(1, 1, 3)


def load_pool(root, workers):
    pairs = []
    for mask in sorted((root / "full_mask").glob("*.png")):
        match = MASK_NAME.fullmatch(mask.stem)
        raw = root / "linearraw_png" / f"{match[1] if match else mask.stem}.png"
        if raw.is_file():
            pairs.append((mask, raw))
    sources = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for item in executor.map(load_source, pairs):
            if item is not None:
                sources.setdefault(item[0], item)
    print(f"Usable full-mask sources: {len(sources)} ({len(pairs)} paired mask files)", flush=True)
    return list(sources.values())


def sample_layout(args, rng):
    """Choose a target and split all background into individually smaller pieces."""
    band_index = int(rng.choice(len(AREA_BANDS), p=AREA_BAND_WEIGHTS))
    band, low, high = AREA_BANDS[band_index]
    target_fraction = float(rng.uniform(low, high))
    # A target near the lower bound needs more fragments so no single
    # background region can become larger than the target.
    minimum = max(args.min_background_fragments,
                  int(np.ceil((1 - target_fraction) / (target_fraction * 0.75))))
    if minimum > args.max_background_fragments:
        raise ValueError("max-background-fragments is too small for the target area range")
    # Very large targets leave a thin background band. Asking the raster
    # partitioner for eight connected cells in that band is occasionally
    # impossible even though the requested fractions are mathematically valid.
    # Reduce only the upper end of the fragment range in that case.
    if target_fraction >= 0.80:
        fragment_cap = min(args.max_background_fragments, 4)
    elif target_fraction >= 0.70:
        fragment_cap = min(args.max_background_fragments, 6)
    else:
        fragment_cap = args.max_background_fragments
    fragment_cap = max(minimum, fragment_cap)
    background_count = int(rng.integers(minimum, fragment_cap + 1))
    remaining = 1.0 - target_fraction
    cap = target_fraction * 0.75
    mean = remaining / background_count
    background = np.full(background_count, mean, dtype=np.float64)
    # Preserve modest size variation only when the area budget leaves room;
    # at the minimum fragment count, equal pieces are the only feasible split.
    if mean < cap * 0.92:
        background *= rng.uniform(0.98, 1.02, background_count)
        background *= remaining / background.sum()
    # A sizeable second pure patch makes color separation necessary even when
    # two independent candidates have similar areas.
    if target_fraction <= 0.40 and rng.random() < 0.6:
        runner = min(target_fraction * rng.uniform(0.7, 0.97), remaining * 0.7)
        background[1:] *= (remaining - runner) / background[1:].sum()
        background[0] = runner
    return np.r_[target_fraction, background], band, True


def partition(count, rng, fractions=None):
    """Area-calibrated power cells with nonlinear spatial warping.

    All output masks must be connected and within 1.2 percentage points of
    their requested areas. Bounded retries never silently change the curriculum.
    """
    if count == 1:
        return [np.ones((HEIGHT, WIDTH), dtype=np.uint8)]
    if fractions is None:
        fractions = np.full(count, 1 / count)
    from regions import power_partition
    last_error = None
    for _ in range(4):
        try:
            return power_partition(fractions, rng, WIDTH, HEIGHT)
        except RuntimeError as error:
            last_error = error
    raise RuntimeError(f"could not create a connected partition after retries: {last_error}")


def encode_runs(mask):
    flat = mask.ravel()
    starts = np.flatnonzero(flat & np.r_[True, ~flat[:-1]])
    ends = np.flatnonzero(flat & np.r_[~flat[1:], True]) + 1
    return [[int(start), int(end - start)] for start, end in zip(starts, ends)]


def compose(pool, args, rng):
    from structured_scene import compose_scene
    return compose_scene(pool, args, rng, sample_layout, partition, encode_runs)


def write_png(path, image):
    if not cv2.imwrite(str(path), image, PNG_OPTIONS):
        raise OSError(f"Could not write {path}")


def norm_srgb(image):
    """Per-image min-max normalize linear RGB and apply the sRGB transfer curve."""
    x = image.astype(np.float32) / 255.0
    low, high = float(x.min()), float(x.max())
    x = (x - low) / (high - low) if high > low else np.zeros_like(x)
    encoded = np.where(x <= 0.0031308, 12.92 * x,
                       1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.rint(encoded.clip(0, 1) * 255).astype(np.uint8)


def write_preview(output, limit=10):
    with (output / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))[:limit]
    scale = 4
    panel_width, panel_height = WIDTH * scale, HEIGHT * scale
    row_height = 44 + panel_height
    sheet = np.full((len(rows) * row_height, panel_width * 3, 3), 245, dtype=np.uint8)
    for row_index, row in enumerate(rows):
        y = row_index * row_height
        cv2.putText(sheet, (f"{row['sample']}  target={float(row['gt_fraction']):.1%}  "
                            f"band={row['area_band']}  bg={row['background_mode']}"),
                    (6, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1,
                    cv2.LINE_AA)
        for column, label in enumerate(("norm sRGB input", "GT overlay", "regions")):
            cv2.putText(sheet, label, (column * panel_width + 6, y + 37),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
        image = cv2.imread(str(output / row["image_linear"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(output / row["mask"]), cv2.IMREAD_GRAYSCALE)
        regions = cv2.imread(str(output / row["instance_mask"]), cv2.IMREAD_COLOR)
        if image is None or mask is None or regions is None:
            raise ValueError(f"Could not read preview inputs for {row['sample']}")
        image = cv2.imread(str(output / row["image_norm_srgb"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read normalized preview input for {row['sample']}")
        overlay = image.copy()
        target_pixels = mask > 0
        tint = np.array([48, 48, 232], dtype=np.float32)
        overlay[target_pixels] = np.rint(
            0.58 * overlay[target_pixels] + 0.42 * tint).astype(np.uint8)
        panels = (image, overlay, regions)
        for column, panel in enumerate(panels):
            resized = cv2.resize(panel, (panel_width, panel_height),
                                 interpolation=cv2.INTER_NEAREST)
            x = column * panel_width
            sheet[y + 44:y + row_height, x:x + panel_width] = resized
    write_png(output / "preview.png", sheet)


def generate(args, output, pool):
    rng = np.random.default_rng(args.seed)
    (output / "images_linear").mkdir()
    (output / "images_norm_srgb").mkdir()
    (output / "masks").mkdir()
    (output / "instances").mkdir()
    (output / "instance_ids").mkdir()
    (output / "region_ids").mkdir()
    fields = ("sample", "split", "image_linear", "image_norm_srgb", "mask", "tile_count",
              "gt_tile", "gt_fraction", "area_band", "background_mode",
              "instance_mask", "instance_ids", "region_ids", "tiles")
    distribution = Counter()
    bands = Counter()
    background_modes = Counter()
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(1, args.count + 1):
            image, target, tiles, winner, fragmented = compose(pool, args, rng)
            sample = f"addv3_{index:06d}"
            image_path = f"images_linear/{sample}.png"
            image_norm_path = f"images_norm_srgb/{sample}.png"
            mask_path = f"masks/{sample}.png"
            write_png(output / image_path, image)
            write_png(output / image_norm_path, norm_srgb(image))
            write_png(output / mask_path, target)
            instance_path = f"instances/{sample}.png"
            labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            region_labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
            for tile in tiles:
                for start, length in tile["runs"]:
                    labels.ravel()[start:start + length] = tile["color_id"]
                    region_labels.ravel()[start:start + length] = tile["region_id"]
            write_png(output / "instance_ids" / f"{sample}.png", labels)
            write_png(output / "region_ids" / f"{sample}.png", region_labels)
            # Stable visualization without consuming the scene RNG.
            palette = np.random.default_rng(0).integers(40, 256, (256, 3), dtype=np.uint8)
            palette[0] = 0
            write_png(output / instance_path, palette[labels])
            bands[tiles[0]["area_band"]] += 1
            distribution[len(tiles)] += 1
            background_mode = "mosaic_shape_overlap"
            background_modes[background_mode] += 1
            writer.writerow({
                "sample": sample, "split": "train", "image_linear": image_path,
                "image_norm_srgb": image_norm_path,
                "mask": mask_path, "tile_count": len(tiles), "gt_tile": winner,
                "gt_fraction": tiles[winner]["area_fraction"],
                "area_band": tiles[0]["area_band"], "background_mode": background_mode,
                "instance_mask": instance_path,
                "instance_ids": f"instance_ids/{sample}.png",
                "region_ids": f"region_ids/{sample}.png",
                "tiles": json.dumps(tiles, separators=(",", ":")),
            })
            if index % 1000 == 0 or index == args.count:
                print(f"Generated {index:,}/{args.count:,}", flush=True)
    settings = {
        "generator_version": "structured_complex_texture_v4",
        "area_bands": {name: {"range": [low, high], "weight": weight}
                       for (name, low, high), weight in zip(AREA_BANDS, AREA_BAND_WEIGHTS)},
        "actual_area_bands": dict(bands), "background_mode_counts": dict(background_modes),
        "pure_generation": "base colors with optional multiscale achromatic texture (7 types, depth 0.07-0.18); white eligible, black excluded from GT",
        "gt_rule": "largest visible non-black 4-connected base-color component",
        "instance_ids_semantics": "same base color shares an ID including brightness texture; no unlabelled pixels",
        "region_ids_semantics": "distinct visible 4-connected components",
        "count": args.count, "seed": args.seed, "source_root": str(args.source_root.resolve()),
        "source_count": len(pool), "width": WIDTH, "height": HEIGHT,
        "fragmented_background_prob": args.fragmented_background_prob,
        "min_background_fragments": args.min_background_fragments,
        "max_background_fragments": args.max_background_fragments,
        "gain_rgb_range": [args.gain_min, args.gain_max], "tile_count_distribution": dict(sorted(distribution.items())),
    }
    (output / "generation.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    write_preview(output)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=HERE.parent / "v1")
    parser.add_argument("--output", type=Path, default=HERE / "generated")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--fragmented-background-prob", type=float, default=1.0,
                        help="Deprecated; v1_addv3 always uses fragmented backgrounds.")
    parser.add_argument("--min-background-fragments", type=int, default=4)
    parser.add_argument("--max-background-fragments", type=int, default=8)
    parser.add_argument("--gain-min", type=float, default=0.3)
    parser.add_argument("--gain-max", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--workers", type=int, default=4, help="Parallel source decoders.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace output only after the new dataset is completely generated.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 0 <= args.fragmented_background_prob <= 1:
        parser.error("fragmented-background-prob must be in [0, 1]")
    if not 2 <= args.min_background_fragments <= args.max_background_fragments <= 8:
        parser.error("require 2 <= min-background-fragments <= max-background-fragments <= 8")
    if args.count < 1 or args.workers < 1 or args.seed < 0:
        parser.error("count and workers must be positive and seed nonnegative")
    if not 0 < args.gain_min <= args.gain_max:
        parser.error("gain bounds must satisfy 0 < gain-min <= gain-max")
    if args.output.exists() and not args.overwrite:
        parser.error(f"output already exists: {args.output}")
    cv2.setNumThreads(1)
    pool = load_pool(args.source_root, args.workers)
    if len(pool) < args.max_background_fragments + 1:
        parser.error(f"need at least {args.max_background_fragments + 1} distinct full-mask sources")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.output.name}-", dir=args.output.parent) as path:
        staging = Path(path) / "dataset"
        staging.mkdir()
        generate(args, staging, pool)
        if args.output.exists():
            backup = Path(path) / "previous"
            try:
                args.output.rename(backup)
            except OSError as error:
                # Windows-mounted filesystems such as /mnt/d may reject
                # directory rename even though file rename is supported.
                if error.errno not in (errno.EACCES, errno.EXDEV):
                    raise
                shutil.rmtree(args.output)
                staging.rename(args.output)
            else:
                try:
                    staging.rename(args.output)
                except Exception:
                    backup.rename(args.output)
                    raise
                shutil.rmtree(backup)
        else:
            staging.rename(args.output)
    print(f"Saved to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
