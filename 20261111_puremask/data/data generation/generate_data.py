"""Generate v1_addv8 mosaics with v1_addv6 block counts and RGB gains in [0, 5)."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory, mkdtemp

import cv2
import numpy as np

CODE = Path(__file__).resolve().parent / "code"
sys.path.insert(0, str(CODE))
from v1_addv3.generate_data import load_pool
from v1_addv6.generate_data import (
    HEIGHT, WIDTH, INSTANCE_PALETTE, compose_scene, make_preview, norm_srgb,
    shared_illumination, write_png,
)

HERE = Path(__file__).resolve().parent


def load_v6_block_counts(manifest_path):
    """Return empirical v6 tile-count histograms for color and pattern layouts."""
    counts = {"color_blocks": Counter(), "pattern": Counter()}
    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            scene_type = row["scene_type"]
            target = ("color_blocks" if scene_type == "illumination" else
                      "pattern" if scene_type == "pattern" else None)
            if target is not None:
                counts[target][int(row["tile_count"])] += 1
    if not counts["color_blocks"] or not counts["pattern"]:
        raise ValueError(f"No v6 illumination/pattern tile counts found in {manifest_path}")
    return {name: dict(histogram) for name, histogram in counts.items()}


def sample_v6_block_count(rng, histogram):
    values = np.asarray(sorted(histogram), dtype=np.int64)
    weights = np.asarray([histogram[int(value)] for value in values], dtype=np.float64)
    weights /= weights.sum()
    return int(rng.choice(values, p=weights))


def make_mosaic(rng, count):
    """Make a warped Voronoi mosaic with exactly count non-empty cells."""
    if count < 1 or count > WIDTH * HEIGHT:
        raise ValueError(f"Unsupported block count: {count}")
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    points = np.stack((xx + 2 * np.sin(yy / 7),
                       yy + 2 * np.sin(xx / 9)), axis=-1)
    for _ in range(2000):
        if count >= 4:
            centers = rng.uniform([0, 0], [WIDTH - 1, HEIGHT - 1], (count - 2, 2))
            fragments = np.clip(centers[0] + rng.uniform(-8, 8, (2, 2)),
                                [0, 0], [WIDTH - 1, HEIGHT - 1])
            seeds = np.concatenate((centers, fragments))
        else:
            seeds = rng.uniform([0, 0], [WIDTH - 1, HEIGHT - 1], (count, 2))
        distances = np.square(points[:, :, None, :] - seeds[None, None, :, :]).sum(axis=-1)
        labels = distances.argmin(axis=-1).astype(np.uint16) + 1
        if np.unique(labels).size == count:
            return labels.astype(np.uint8)
    raise RuntimeError(f"Could not realize {count} non-empty Voronoi blocks")


def make_layout(rng, scene_type, block_count):
    """Create palette IDs and instance IDs, preserving one whole-pattern instance."""
    if scene_type == "color_blocks":
        ids = make_mosaic(rng, block_count)
        return ids.copy(), ids, np.zeros(ids.shape, dtype=bool), {
            "pattern_shape": "", "motif_size": 0, "pattern_instance_id": 0,
        }
    if scene_type != "pattern":
        raise ValueError(f"Unknown scene type: {scene_type}")
    if block_count < 3:
        raise ValueError("Pattern scenes need at least two instance blocks")

    background_count = block_count - 1
    motif_color_count = min(3, background_count)
    for _ in range(500):
        pattern_scene = compose_scene(rng, "pattern")
        pattern = pattern_scene["pattern_mask"].astype(bool)
        source_motif_ids = pattern_scene["instance_ids"]
        motif_labels = np.unique(source_motif_ids[pattern])
        if motif_labels.size < motif_color_count:
            continue
        motif_labels = motif_labels[:motif_color_count]
        background_ids = make_mosaic(rng, background_count)
        if np.unique(background_ids[~pattern]).size != background_count:
            continue
        palette_ids = background_ids.copy()
        for motif_index, motif_label in enumerate(motif_labels, start=1):
            palette_ids[pattern & (source_motif_ids == motif_label)] = background_count + motif_index
        remaining_motif = pattern & ~np.isin(source_motif_ids, motif_labels)
        if remaining_motif.any():
            palette_ids[remaining_motif] = background_count + 1
        instance_ids = background_ids.copy()
        pattern_id = background_count + 1
        instance_ids[pattern] = pattern_id
        return palette_ids, instance_ids, pattern, {
            "pattern_shape": pattern_scene["metadata"]["pattern_shape"],
            "motif_size": int(pattern_scene["metadata"]["motif_size"]),
            "pattern_instance_id": int(pattern_id),
        }
    raise RuntimeError(f"Could not build a pattern with {block_count} instance blocks")


def sample_gain_rgb(rng):
    return rng.uniform(0.0, 5.0, size=3)


def bilateral_filter_rgb(image):
    """Apply the bilateral-filter parameters used by the V8 branch inputs."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an HxWx3 uint8 image")
    return cv2.bilateralFilter(
        image, d=7, sigmaColor=40, sigmaSpace=5,
        borderType=cv2.BORDER_REFLECT_101)


def grayworld_norm_srgb(linear):
    means = linear.mean(axis=(0, 1), dtype=np.float64)
    gains = np.divide(means.mean(), means, out=np.ones_like(means), where=means > 0)
    return norm_srgb(linear * gains), gains


def connected_regions(instance_ids):
    region_ids = np.zeros(instance_ids.shape, dtype=np.uint16)
    region_offset = 0
    for instance_id in np.unique(instance_ids):
        count, components = cv2.connectedComponents(
            (instance_ids == instance_id).astype(np.uint8), connectivity=4)
        support = components > 0
        region_ids[support] = components[support] + region_offset
        region_offset += count - 1
    return region_ids


def create_sample(output, rng, pool, index, scene_type, block_count):
    palette_ids, instance_ids, pattern, layout_metadata = make_layout(
        rng, scene_type, block_count)
    palette_colors = np.unique(palette_ids)
    source_indices = rng.choice(len(pool), size=len(palette_colors), replace=False)
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    tiles = []
    pattern_instance_id = layout_metadata["pattern_instance_id"]
    for palette_id, source_index in zip(palette_colors, source_indices):
        source_name, mask_name, base_bgr = pool[int(source_index)]
        base_rgb = base_bgr.reshape(3)[::-1]
        gain_rgb = sample_gain_rgb(rng)
        support = palette_ids == palette_id
        image[support] = base_rgb * gain_rgb
        if scene_type == "pattern" and int(palette_id) >= block_count:
            instance_id = pattern_instance_id
        else:
            instance_id = int(palette_id)
        tiles.append({
            "palette_id": int(palette_id),
            "instance_id": int(instance_id),
            "source_png": f"v1/linearraw_png/{source_name}.png",
            "source_mask": f"v1/full_mask/{mask_name}",
            "source_rgb": base_rgb.tolist(),
            "gain_rgb": gain_rgb.tolist(),
            "color_rgb": (base_rgb * gain_rgb).tolist(),
            "area_pixels": int(support.sum()),
        })

    illumination, lighting = shared_illumination(HEIGHT, WIDTH, rng)
    linear = np.rint((image * illumination[..., None]).clip(0, 255)).astype(np.uint8)
    grayworld, grayworld_gains = grayworld_norm_srgb(linear)
    boundary = np.zeros(instance_ids.shape, dtype=bool)
    vertical = instance_ids[1:] != instance_ids[:-1]
    horizontal = instance_ids[:, 1:] != instance_ids[:, :-1]
    boundary[1:] |= vertical
    boundary[:-1] |= vertical
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    region_ids = connected_regions(instance_ids)
    areas = np.bincount(region_ids.ravel())[1:]
    mask = (region_ids == int(areas.argmax() + 1)).astype(np.uint8) * 255

    sample = f"addv8_raw_{index:06d}"
    norm_rgb = norm_srgb(linear)[..., ::-1]
    grayworld_bgr = grayworld[..., ::-1]
    image_paths = {
        "image_linear": ("images_linear", linear[..., ::-1]),
        "image_norm_srgb": ("images_norm_srgb", norm_rgb),
        "image_grayworld_norm_srgb": ("images_grayworld_norm_srgb", grayworld_bgr),
        "image_norm_srgb_bilateral_filtered": (
            "images_norm_srgb_bilateral_filtered", bilateral_filter_rgb(norm_rgb)),
        "image_grayworld_norm_srgb_bilateral_filtered": (
            "images_grayworld_norm_srgb_bilateral_filtered",
            bilateral_filter_rgb(grayworld_bgr)),
        "instance_ids": ("instance_ids", instance_ids),
        "instance_mask": ("instances", INSTANCE_PALETTE[instance_ids]),
        "palette_ids": ("palette_ids", palette_ids),
        "region_ids": ("region_ids", region_ids),
        "boundary_mask": ("boundary_masks", boundary.astype(np.uint8) * 255),
        "pattern_mask": ("pattern_masks", pattern.astype(np.uint8) * 255),
        "mask": ("masks", mask),
    }
    row = {
        "sample": sample,
        "split": "train",
        "scene_type": scene_type,
        "v6_reference_scene_type": "illumination" if scene_type == "color_blocks" else "pattern",
        "v6_target_block_count": block_count,
        "tile_count": int(palette_colors.size),
        "instance_count": int(np.unique(instance_ids).size),
        "pattern_instance_id": pattern_instance_id,
        "gt_fraction": float((mask > 0).mean()),
        "motif_size": layout_metadata["motif_size"],
        "pattern_shape": layout_metadata["pattern_shape"],
        "grayworld_gain_rgb": json.dumps(grayworld_gains.tolist()),
        "lighting": json.dumps(lighting),
        "tiles": json.dumps(tiles, separators=(",", ":")),
    }
    for key, (folder, pixels) in image_paths.items():
        destination = output / folder / f"{sample}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_png(destination, pixels)
        row[key] = str(destination.relative_to(output))
    if row["instance_count"] != block_count:
        raise AssertionError(
            f"Expected {block_count} instances, found {row['instance_count']} for {sample}")
    return row


def generate_index(index, output, seed, pool, count_histograms):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    scene_type = "pattern" if index % 2 == 0 else "color_blocks"
    histogram_name = "pattern" if scene_type == "pattern" else "color_blocks"
    block_count = sample_v6_block_count(rng, count_histograms[histogram_name])
    return create_sample(output, rng, pool, index, scene_type, block_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="PureMask data directory containing v1/ and v1_addv6/")
    parser.add_argument("--output", type=Path, default=HERE / "generated_full")
    parser.add_argument("--v6-manifest", type=Path,
                        help="Override data-root/v1_addv6/generated_full/manifest.csv")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the output directory after generation succeeds")
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.seed < 0:
        parser.error("count and workers must be positive and seed must be nonnegative")
    data_root = args.data_root.resolve()
    v6_manifest = args.v6_manifest or data_root / "v1_addv6/generated_full/manifest.csv"
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        parser.error(f"output already exists: {output}")
    count_histograms = load_v6_block_counts(v6_manifest)
    cv2.setNumThreads(1)
    pool = load_pool(data_root / "v1", workers=args.workers)
    if len(pool) < max(count_histograms["color_blocks"]):
        raise ValueError(
            f"Need at least {max(count_histograms['color_blocks'])} distinct source colors, "
            f"found {len(pool)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        directory = Path(temporary) / output.name
        directory.mkdir()
        generate = partial(generate_index, output=directory, seed=args.seed,
                           pool=pool, count_histograms=count_histograms)
        indices = range(1, args.count + 1)
        if args.workers == 1:
            rows = list(map(generate, indices))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                rows = list(executor.map(generate, indices, chunksize=8))
        with (directory / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        make_preview(directory, rows[:10])
        metadata = {
            "generator_version": "raw_palette_blocks_v6_count_sampled_rgb_gain_0_5_v1",
            "source_manifest": str((data_root / "v1/full_mask").resolve()),
            "source_pool": str((data_root / "v1/linearraw_png").resolve()),
            "source_images": len(pool), "count": args.count, "seed": args.seed,
            "workers": args.workers, "width": WIDTH, "height": HEIGHT,
            "v6_reference_manifest": str(v6_manifest.resolve()),
            "v6_empirical_count_histograms": {
                kind: {str(value): number for value, number in sorted(hist.items())}
                for kind, hist in count_histograms.items()},
            "scene_mix": {"color_blocks": (args.count + 1) // 2,
                          "pattern": args.count // 2},
            "instance_id_rule": "One ID per pure-color region; all pixels in the pattern mask share one ID.",
            "palette_rule": "Sample distinct v1 source RGB medians. Independently sample R, G and B gains from uniform [0,5).",
            "pattern_rule": "The pattern contains three palette colors, all grouped under one pattern instance ID.",
            "lighting_rule": "Apply the v1_addv6 shared smooth spatial illumination field after palette RGB gains.",
            "grayworld_rule": "Apply mean(RGB)/mean(channel) diagonal gains to the linear image, then per-image min-max normalize, standard sRGB encode and round to uint8.",
            "bilateral_filter": {"d": 7, "sigma_color": 40, "sigma_space": 5,
                                 "border_type": "BORDER_REFLECT_101"},
            "bilateral_outputs": ["images_norm_srgb_bilateral_filtered",
                                  "images_grayworld_norm_srgb_bilateral_filtered"],
            "training_columns": ["image_norm_srgb", "image_grayworld_norm_srgb",
                                 "instance_ids", "pattern_mask"],
        }
        (directory / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if output.exists():
            backup = Path(mkdtemp(prefix=f".{output.name}-backup-", dir=output.parent))
            backup.rmdir()
            output.rename(backup)
            try:
                directory.rename(output)
            except Exception:
                backup.rename(output)
                raise
            shutil.rmtree(backup)
        else:
            directory.rename(output)
    print(f"Generated {args.count:,} samples in {output}", flush=True)


if __name__ == "__main__":
    main()
