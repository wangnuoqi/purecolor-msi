"""Generate brown-gray color boundaries under shared smooth illumination."""
from __future__ import annotations

import argparse
import csv
from functools import partial
import json
import multiprocessing
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 64, 48
INSTANCE_PALETTE = np.random.default_rng(0).integers(40, 256, (256, 3), dtype=np.uint8)
INSTANCE_PALETTE[0] = 0


def norm_srgb(image: np.ndarray) -> np.ndarray:
    x = image.astype(np.float32) / 255.0
    low, high = float(x.min()), float(x.max())
    x = (x - low) / (high - low) if high > low else np.zeros_like(x)
    encoded = np.where(x <= 0.0031308, 12.92 * x,
                       1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.rint(encoded.clip(0, 1) * 255).astype(np.uint8)


def set_black_gray_luminance(image_srgb: np.ndarray, black_mask: np.ndarray,
                             gray_mask: np.ndarray, rng: np.random.Generator,
                             boundary_case=None):
    """Set contiguous linear-luminance ranges in the actual sRGB model input."""
    height, width = black_mask.shape
    if boundary_case is None:
        boundary_case = bool(rng.random() < 0.25)
    if boundary_case:
        black_max, gray_min = 24, 25
    else:
        black_max = int(rng.integers(16, 21))
        gray_min = int(rng.integers(42, 56))
    black_min = int(rng.integers(0, min(6, black_max + 1)))
    gray_max = int(rng.integers(max(gray_min + 1, 86), 146))
    black_distance = cv2.distanceTransform(black_mask.astype(np.uint8), cv2.DIST_L2, 3)
    gray_distance = cv2.distanceTransform(gray_mask.astype(np.uint8), cv2.DIST_L2, 3)
    black_scale = np.clip((black_distance - 1) / max(1, float(black_distance.max()) - 1), 0, 1)
    gray_scale = np.clip((gray_distance - 1) / max(1, float(gray_distance.max()) - 1), 0, 1)
    linear_y = np.zeros((height, width), dtype=np.float32)
    linear_y[black_mask] = black_max - black_scale[black_mask] * (black_max - black_min)
    linear_y[gray_mask] = gray_min + gray_scale[gray_mask] * (gray_max - gray_min)
    normalized = linear_y / 255.0
    encoded = np.where(normalized <= 0.0031308, 12.92 * normalized,
                       1.055 * np.power(normalized, 1 / 2.4) - 0.055)
    gray_codes = np.rint(encoded.clip(0, 1) * 255).astype(np.uint8)
    output = image_srgb.copy()
    output[black_mask] = gray_codes[black_mask, None]
    output[gray_mask] = gray_codes[gray_mask, None]
    return output, {"black_linear_y": [black_min, black_max],
                    "gray_linear_y": [gray_min, gray_max],
                    "boundary_linear_y": 24.5,
                    "boundary_case": boundary_case,
                    "field": "smooth distance-from-region-boundary ramp"}


def split_dark_neutral_ids(image_srgb: np.ndarray, instance_ids: np.ndarray,
                           mask: np.ndarray, known_black_ids=()):
    """Give near-neutral pixels below linear mean Y=25 their own black ID."""
    srgb = image_srgb.astype(np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92,
                      ((srgb + 0.055) / 1.055) ** 2.4) * 255.0
    luminance = linear.mean(axis=2)
    neutral = (linear.max(axis=2) - linear.min(axis=2)) <= np.maximum(
        1.0, 0.08 * luminance)
    dark_neutral = (luminance < 25.0) & neutral

    output_ids = instance_ids.copy().astype(np.uint8)
    output_mask = mask.copy()
    black_ids = set(int(value) for value in known_black_ids)
    used_ids = set(int(value) for value in np.unique(output_ids))
    next_id = 1
    for color_id in np.unique(instance_ids):
        color_id = int(color_id)
        if color_id == 0:
            continue
        color_pixels = instance_ids == color_id
        candidates = color_pixels & dark_neutral
        if color_id in black_ids or not candidates.any():
            continue
        if np.array_equal(candidates, color_pixels):
            black_ids.add(color_id)
            continue
        while next_id in used_ids and next_id <= 255:
            next_id += 1
        if next_id > 255:
            raise ValueError("No free instance ID for dark neutral pixels")
        output_ids[candidates] = next_id
        output_mask[candidates] = 0
        black_ids.add(next_id)
        used_ids.add(next_id)
        next_id += 1
    return output_ids, output_mask, black_ids


def group_pattern_ids(instance_ids: np.ndarray, pattern_mask: np.ndarray):
    """Assign the full pattern area one fresh ID and preserve all outside IDs."""
    ids = instance_ids.copy()
    pattern = pattern_mask.astype(bool)
    if not pattern.any():
        return ids, None
    new_id = int(ids.max()) + 1
    if new_id > np.iinfo(ids.dtype).max:
        raise ValueError(f"No free instance ID for pattern group in {ids.dtype}")
    ids[pattern] = new_id
    return ids, new_id


def rgb_uv(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    linear = np.where(x <= 0.04045, x / 12.92,
                      ((x + 0.055) / 1.055) ** 2.4)
    log = np.log(np.maximum(linear, 1e-9))
    return np.array([log[0] - log[1], log[2] - log[1]], dtype=np.float32)


def shared_illumination(height: int, width: int, rng: np.random.Generator):
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    angle = float(rng.uniform(0, 2 * np.pi))
    projection = xx * np.cos(angle) + yy * np.sin(angle)
    position = (projection - projection.min()) / max(float(np.ptp(projection)), 1e-6)
    low = float(rng.uniform(0.32, 0.62))
    high = float(rng.uniform(1.15, 1.85))
    ramp = position * position * (3 - 2 * position)
    gain = low + (high - low) * ramp

    fields = []
    for kind, sign in (("bright", 1), ("dark", -1)):
        center_x = float(rng.uniform(.15, .85) * width)
        center_y = float(rng.uniform(.15, .85) * height)
        sigma_x = float(rng.uniform(.18, .32) * width)
        sigma_y = float(rng.uniform(.18, .32) * height)
        strength = float(rng.uniform(.12, .28)) * sign
        spot = np.exp(-.5 * (((xx - center_x) / sigma_x) ** 2 +
                             ((yy - center_y) / sigma_y) ** 2))
        gain *= 1 + strength * spot
        fields.append({"kind": kind, "center_xy": [center_x, center_y],
                       "sigma_xy": [sigma_x, sigma_y], "strength": strength})
    return gain, {"angle_radians": angle, "low_gain": low, "high_gain": high,
                  "local_fields": fields}


def compose_pair_scene(rng: np.random.Generator, width=WIDTH, height=HEIGHT):
    """Make adjacent differently labeled brown/gray areas and shared lighting."""
    yy, xx = np.mgrid[:height, :width]
    center = float(rng.uniform(.43, .57) * width)
    slope = float(rng.uniform(-.28, .28))
    wave_amp = float(rng.uniform(1.0, 3.2))
    wave_period = float(rng.uniform(height * .55, height * 1.2))
    phase = float(rng.uniform(0, 2 * np.pi))
    boundary_x = (center + slope * (yy - (height - 1) / 2) +
                  wave_amp * np.sin(2 * np.pi * yy / wave_period + phase))
    brown_side = xx < boundary_x
    ids = np.where(brown_side, 1, 2).astype(np.uint8)

    gray_level = float(rng.uniform(95, 175))
    scale = float(rng.uniform(.72, 1.12))
    brown_rgb = np.array([gray_level * scale * 1.12,
                          gray_level * scale,
                          gray_level * scale * .88], dtype=np.float32).clip(18, 220)
    gray_rgb = np.full(3, gray_level, dtype=np.float32)
    brown_uv_distance = float(np.linalg.norm(rgb_uv(brown_rgb) - rgb_uv(gray_rgb)))

    base_rgb = np.where(brown_side[..., None], brown_rgb, gray_rgb)
    gain, lighting = shared_illumination(height, width, rng)
    image_rgb = np.rint((base_rgb * gain[..., None]).clip(0, 253)).astype(np.uint8)
    boundary = np.zeros((height, width), dtype=bool)
    boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]

    brown_area = int((ids == 1).sum())
    gray_area = int((ids == 2).sum())
    target_id = 1 if brown_area >= gray_area else 2
    mask = np.where(ids == target_id, 255, 0).astype(np.uint8)
    metadata = {
        "brown_id": 1, "gray_id": 2, "target_id": target_id,
        "brown_rgb": np.rint(brown_rgb).astype(int).tolist(),
        "gray_rgb": np.rint(gray_rgb).astype(int).tolist(),
        "brown_gray_uv_distance": brown_uv_distance,
        "brown_pixels": brown_area, "gray_pixels": gray_area,
        "lighting": lighting,
    }
    return image_rgb, ids, boundary, mask, metadata


def compose_scene(rng: np.random.Generator, kind: str, width=WIDTH, height=HEIGHT):
    """Build one illumination, black-gray, brown-gray, or variable-pattern scene."""
    if kind == "brown_gray":
        image, ids, boundary, mask, meta = compose_pair_scene(rng, width, height)
        pattern = np.zeros((height, width), dtype=bool)
        meta["scene_type"] = kind
        return {"image_rgb": image, "instance_ids": ids, "boundary_mask": boundary,
                "pattern_mask": pattern, "mask": mask, "metadata": meta}

    yy, xx = np.mgrid[:height, :width]
    if kind in ("illumination", "black_gray"):
        if kind == "black_gray":
            boundary_x = (width * rng.uniform(.40, .60) +
                          rng.uniform(-.18, .18) * (yy - height / 2) +
                          rng.uniform(1.0, 3.0) * np.sin(yy / rng.uniform(5, 12) + rng.uniform(0, 6)))
            gray_side = xx >= boundary_x
            ids = np.where(gray_side, 2, 1).astype(np.uint8)
            black_rgb = np.array([rng.uniform(5, 13)] * 3, dtype=np.float32)
            gray_level = float(rng.uniform(82, 138))
            gray_rgb = np.array([gray_level] * 3, dtype=np.float32)
            base = np.where(gray_side[..., None], gray_rgb, black_rgb)
            gain, lighting = shared_illumination(height, width, rng)
            lit = base * gain[..., None]
            # The black class remains dark; only gray receives the broad light change.
            lit[~gray_side] = np.minimum(lit[~gray_side], 18)
            lit[gray_side] = np.maximum(lit[gray_side], 42)
            image = np.rint(lit.clip(0, 253)).astype(np.uint8)
            boundary = np.zeros((height, width), dtype=bool)
            boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
            boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]
            areas = [int((ids == i).sum()) for i in (1, 2)]
            target = 1 if areas[0] >= areas[1] else 2
            meta = {"scene_type": kind, "black_id": 1, "gray_id": 2,
                    "known_black_ids": [1],
                    "black_rgb": np.rint(black_rgb).astype(int).tolist(),
                    "gray_rgb": np.rint(gray_rgb).astype(int).tolist(),
                    "black_pixels": areas[0], "gray_pixels": areas[1],
                    "lighting": lighting,
                    "black_mask": ~gray_side, "gray_mask": gray_side}
        else:
            # A simple irregular Voronoi mosaic receives one shared smooth gain field.
            count = int(rng.integers(3, 7))
            seeds = np.c_[rng.uniform(0, width, count), rng.uniform(0, height, count)]
            distances = (xx[..., None] - seeds[None, None, :, 0]) ** 2 + \
                        (yy[..., None] - seeds[None, None, :, 1]) ** 2
            ids = (distances.argmin(2) + 1).astype(np.uint8)
            colors = []
            for _ in range(count):
                colors.append(rng.uniform(35, 220, 3).astype(np.float32))
            base = np.stack(colors)[ids - 1]
            gain, lighting = shared_illumination(height, width, rng)
            image = np.rint((base * gain[..., None]).clip(0, 253)).astype(np.uint8)
            boundary = np.zeros((height, width), dtype=bool)
            boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
            boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]
            boundary[1:, :] |= ids[1:, :] != ids[:-1, :]
            boundary[:-1, :] |= ids[1:, :] != ids[:-1, :]
            areas = np.bincount(ids.ravel())
            target = int(np.argmax(areas[1:]) + 1)
            meta = {"scene_type": kind, "lighting": lighting}
        mask = np.where(ids == target, 255, 0).astype(np.uint8)
        return {"image_rgb": image, "base_rgb": base, "instance_ids": ids, "boundary_mask": boundary,
                "pattern_mask": np.zeros((height, width), dtype=bool), "mask": mask,
                "metadata": meta}

    if kind != "pattern":
        raise ValueError(f"Unknown scene type: {kind}")

    # Start from a multicolor scene, then overlay one repeated motif in a variable shape.
    background_count = int(rng.integers(3, 7))
    background_seeds = np.c_[rng.uniform(0, width, background_count),
                             rng.uniform(0, height, background_count)]
    background_distances = ((xx[..., None] - background_seeds[None, None, :, 0]) ** 2 +
                            (yy[..., None] - background_seeds[None, None, :, 1]) ** 2)
    ids = (background_distances.argmin(2) + 1).astype(np.uint8)
    background_colors = rng.uniform(35, 210, (background_count, 3)).astype(np.float32)
    image = background_colors[ids - 1].copy()

    motif_size = int(rng.integers(4, 10))
    pattern_shape = ("circle", "square", "horizontal_strip", "vertical_strip")[
        int(rng.integers(4))]
    pattern = np.zeros((height, width), dtype=np.uint8)
    if pattern_shape == "circle":
        axes = (int(rng.integers(10, 19)), int(rng.integers(9, 15)))
        center_xy = (int(rng.integers(axes[0], width - axes[0])),
                     int(rng.integers(axes[1], height - axes[1])))
        cv2.ellipse(pattern, center_xy, axes, float(rng.uniform(-25, 25)),
                    0, 360, 1, -1)
    elif pattern_shape == "square":
        side = int(rng.integers(22, 39))
        x0 = int(rng.integers(0, width - side + 1))
        y0 = int(rng.integers(0, height - side + 1))
        cv2.rectangle(pattern, (x0, y0), (x0 + side - 1, y0 + side - 1), 1, -1)
    elif pattern_shape == "horizontal_strip":
        strip_w = int(rng.integers(36, width + 1))
        strip_h = int(rng.integers(12, 25))
        x0, y0 = int(rng.integers(0, width - strip_w + 1)), int(rng.integers(0, height - strip_h + 1))
        cv2.rectangle(pattern, (x0, y0), (x0 + strip_w - 1, y0 + strip_h - 1), 1, -1)
    else:
        strip_w = int(rng.integers(13, 26))
        strip_h = int(rng.integers(28, height + 1))
        x0, y0 = int(rng.integers(0, width - strip_w + 1)), int(rng.integers(0, height - strip_h + 1))
        cv2.rectangle(pattern, (x0, y0), (x0 + strip_w - 1, y0 + strip_h - 1), 1, -1)
    pattern = pattern.astype(bool)

    motif_y, motif_x = np.mgrid[:motif_size, :motif_size]
    anchors = rng.uniform(0, motif_size - 1, (3, 2))
    motif_distances = np.stack([(motif_x - ax) ** 2 + (motif_y - ay) ** 2
                                for ay, ax in anchors])
    motif = motif_distances.argmin(0).astype(np.uint8)
    # Add a small repeated accent so motifs remain recognizable at smaller scales.
    motif[(motif_x + 2 * motif_y) % max(3, motif_size) == 0] = 2
    full_y, full_x = np.mgrid[:height, :width]
    repeated = motif[full_y % motif_size, full_x % motif_size]
    pattern_ids = np.where(pattern, background_count + 1 + repeated, ids).astype(np.uint8)
    ids = pattern_ids
    pattern_colors = rng.uniform(25, 230, (3, 3)).astype(np.float32)
    pattern_rgb = pattern_colors[repeated]
    image[pattern] = pattern_rgb[pattern]
    gain, lighting = shared_illumination(height, width, rng)
    image = np.rint((image * gain[..., None]).clip(0, 253)).astype(np.uint8)
    boundary = np.zeros((height, width), dtype=bool)
    boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]
    boundary[1:, :] |= ids[1:, :] != ids[:-1, :]
    boundary[:-1, :] |= ids[1:, :] != ids[:-1, :]
    background_mask = ~pattern
    background_areas = np.bincount(ids[background_mask].ravel(), minlength=background_count + 4)
    target = int(np.argmax(background_areas[1:background_count + 1]) + 1)
    mask = np.where((ids == target) & background_mask, 255, 0).astype(np.uint8)
    return {"image_rgb": image, "base_rgb": image.copy(),
            "instance_ids": ids, "boundary_mask": boundary,
            "pattern_mask": pattern, "mask": mask,
            "metadata": {"scene_type": kind, "motif_size": motif_size,
                         "pattern_shape": pattern_shape,
                         "pattern_fraction": float(pattern.mean()), "lighting": lighting}}


def write_png(path: Path, image: np.ndarray):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Could not write {path}")


def make_preview(output: Path, rows):
    scale, header = 6, 38
    panel_w, panel_h = WIDTH * scale, HEIGHT * scale
    sheet = np.full((len(rows) * (panel_h + header), panel_w * 4, 3), 246, np.uint8)
    palette = np.random.default_rng(0).integers(40, 256, (256, 3), dtype=np.uint8)
    palette[0] = 0
    for index, row in enumerate(rows):
        y = index * (panel_h + header)
        ids = cv2.imread(str(output / row["instance_ids"]), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(str(output / row["image_norm_srgb"]), cv2.IMREAD_COLOR)
        boundary = cv2.imread(str(output / row["boundary_mask"]), cv2.IMREAD_GRAYSCALE) > 0
        pattern = cv2.imread(str(output / row["pattern_mask"]), cv2.IMREAD_GRAYSCALE) > 0
        mask = cv2.imread(str(output / row["mask"]), cv2.IMREAD_GRAYSCALE)
        pattern_overlay = rgb.copy()
        pattern_overlay[pattern] = (0.5 * pattern_overlay[pattern] +
                                    0.5 * np.array([220, 50, 210])).astype(np.uint8)
        panels = [rgb, palette[ids], pattern_overlay,
                  cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]
        titles = ("lit input", "instance IDs", "pattern area", "target mask")
        cv2.putText(sheet, f"{row['sample']}  {row['scene_type']}", (8, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (20, 20, 20), 1, cv2.LINE_AA)
        for col, (title, panel) in enumerate(zip(titles, panels)):
            x = col * panel_w
            cv2.putText(sheet, title, (x + 6, y + 34), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (20, 20, 20), 1, cv2.LINE_AA)
            sheet[y + header:y + header + panel_h, x:x + panel_w] = cv2.resize(
                panel, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    write_png(output / "preview.png", sheet)


def add_black_gray_band(scene, rng: np.random.Generator):
    """Add adjacent, visibly distinct neutral IDs to an ordinary lit scene."""
    result = dict(scene)
    image = scene["image_rgb"].copy().astype(np.float32)
    ids = scene["instance_ids"].copy().astype(np.uint8)
    mask = scene["mask"].copy()
    height, width = ids.shape
    available = [value for value in range(1, 256) if value not in set(np.unique(ids))]
    if len(available) < 2:
        raise ValueError("No free instance IDs for the black/gray training regions")
    black_id, gray_id = available[:2]

    band_height = int(rng.integers(12, 18))
    y0 = height - band_height
    yy, xx = np.mgrid[:height, :width]
    split = (width * rng.uniform(.42, .58) +
             rng.uniform(-.08, .08) * (yy - (height + y0) / 2) +
             rng.uniform(1, 2.5) * np.sin(yy / rng.uniform(4, 8) + rng.uniform(0, 6)))
    band = yy >= y0
    gray = band & (xx >= split)
    black = band & ~gray

    gain_position = np.clip((xx - (width * .35)) / (width * .55), 0, 1)
    gain_position = gain_position * gain_position * (3 - 2 * gain_position)
    gain = .68 + .72 * gain_position
    black_level = float(rng.uniform(5, 10))
    gray_level = float(rng.uniform(78, 112))
    image[black] = np.minimum(black_level * gain[black, None], 18)
    image[gray] = (gray_level * gain[gray, None]).clip(42, 165)
    ids[black] = black_id
    ids[gray] = gray_id
    mask[band] = 0

    boundary = np.zeros((height, width), dtype=bool)
    boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]
    boundary[1:, :] |= ids[1:, :] != ids[:-1, :]
    boundary[:-1, :] |= ids[1:, :] != ids[:-1, :]
    result.update(image_rgb=np.rint(image.clip(0, 253)).astype(np.uint8),
                  instance_ids=ids, mask=mask, boundary_mask=boundary)
    result["black_gray_masks"] = (black, gray)
    result.pop("image_linear_bgr", None)
    result.pop("image_norm_srgb_bgr", None)
    metadata = dict(scene["metadata"])
    metadata.update(ordinary_black_id=black_id, ordinary_gray_id=gray_id,
                    ordinary_gray_gradient=[.68, 1.4], ordinary_black_has_highlight=False)
    metadata["known_black_ids"] = sorted(set(metadata.get("known_black_ids", [])) | {black_id})
    result["metadata"] = metadata
    return result


def load_v4_scene(root: Path, row):
    image_linear = cv2.imread(str(root / row["image_linear"]), cv2.IMREAD_COLOR)
    image_srgb = cv2.imread(str(root / row["image_norm_srgb"]), cv2.IMREAD_COLOR)
    ids = cv2.imread(str(root / row["instance_ids"]), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(root / row["mask"]), cv2.IMREAD_GRAYSCALE)
    if any(value is None for value in (image_linear, image_srgb, ids, mask)):
        raise ValueError(f"Invalid v1_addv4 source row: {row['sample']}")
    if ids.shape != image_linear.shape[:2] or ids.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Unexpected v1_addv4 dimensions: {row['sample']}")
    boundary = np.zeros(ids.shape, dtype=bool)
    boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]
    boundary[1:, :] |= ids[1:, :] != ids[:-1, :]
    boundary[:-1, :] |= ids[1:, :] != ids[:-1, :]
    return {"image_rgb": cv2.cvtColor(image_linear, cv2.COLOR_BGR2RGB),
            "image_linear_bgr": image_linear, "image_norm_srgb_bgr": image_srgb,
            "instance_ids": ids.astype(np.uint8), "boundary_mask": boundary,
            "pattern_mask": np.zeros(ids.shape, dtype=bool), "mask": mask,
            "metadata": {"scene_type": "illumination", "source_sample": row["sample"],
                         "known_black_ids": [],
                         "lighting": json.loads(row.get("lighting") or "{}")}}


def read_source_rows(manifest: Path, include_tiles=False):
    """Read only source columns needed by generation, streaming when Arrow exists."""
    columns = ["sample", "split", "image_linear", "image_norm_srgb", "mask",
               "instance_ids", "lighting"]
    if include_tiles:
        columns.append("tiles")
    try:
        import pyarrow.csv as arrow_csv
    except ImportError:
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            return [row for row in csv.DictReader(stream)
                    if row.get("split") == "train"]

    reader = arrow_csv.open_csv(
        str(manifest),
        read_options=arrow_csv.ReadOptions(use_threads=True, block_size=1 << 20),
        convert_options=arrow_csv.ConvertOptions(include_columns=columns),
    )
    rows = []
    for batch in reader:
        rows.extend(row for row in batch.to_pylist() if row["split"] == "train")
    return rows


def generate_sample(job, label_transform=None, sample_prefix="addv6"):
    (index, scene_type, rng_state, source_row, add_band, boundary_case,
     source_v4, output) = job
    rng = np.random.default_rng()
    rng.bit_generator.state = rng_state
    if scene_type == "illumination":
        scene = load_v4_scene(source_v4, source_row)
        if add_band:
            scene = add_black_gray_band(scene, rng)
    else:
        scene = compose_scene(rng, scene_type)

    rgb, ids = scene["image_rgb"], scene["instance_ids"]
    boundary, pattern, mask = scene["boundary_mask"], scene["pattern_mask"], scene["mask"]
    meta = scene["metadata"]
    sample = f"{sample_prefix}_{index:06d}"
    paths = {"image_linear": f"images_linear/{sample}.png",
             "image_norm_srgb": f"images_norm_srgb/{sample}.png",
             "mask": f"masks/{sample}.png",
             "instance_mask": f"instances/{sample}.png",
             "instance_ids": f"instance_ids/{sample}.png",
             "region_ids": f"region_ids/{sample}.png",
             "boundary_mask": f"boundary_masks/{sample}.png",
             "pattern_mask": f"pattern_masks/{sample}.png"}
    image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    normalized_input = scene.get("image_norm_srgb_bgr",
                                 cv2.cvtColor(norm_srgb(rgb), cv2.COLOR_RGB2BGR))
    black_gray_masks = scene.get("black_gray_masks")
    if black_gray_masks is None and scene_type == "black_gray":
        black_gray_masks = (meta["black_mask"], meta["gray_mask"])
    known_black_ids = set(int(value) for value in meta.get("known_black_ids", []))
    if black_gray_masks is not None:
        normalized_input, luminance_rule = set_black_gray_luminance(
            normalized_input, black_gray_masks[0], black_gray_masks[1], rng,
            boundary_case=boundary_case)
        meta["black_gray_luminance_rule"] = luminance_rule
    if label_transform is None:
        ids, mask, known_black_ids = split_dark_neutral_ids(
            normalized_input, ids, mask, known_black_ids)
    else:
        source_tiles = json.loads(source_row["tiles"]) if source_row else []
        ids, mask, categories = label_transform(ids, mask, meta, source_tiles)
    ids, pattern_group_id = group_pattern_ids(ids, pattern)
    meta["pattern_group_id"] = pattern_group_id
    boundary = np.zeros(ids.shape, dtype=bool)
    boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    boundary[:, :-1] |= ids[:, 1:] != ids[:, :-1]
    boundary[1:, :] |= ids[1:, :] != ids[:-1, :]
    boundary[:-1, :] |= ids[1:, :] != ids[:-1, :]
    region_ids = np.zeros(ids.shape, dtype=np.uint16)
    next_region = 1
    for color_id in np.unique(ids):
        _, components = cv2.connectedComponents(
            (ids == color_id).astype(np.uint8), connectivity=4)
        for component_id in range(1, int(components.max()) + 1):
            region_ids[components == component_id] = next_region
            next_region += 1
    images = {"image_linear": scene.get("image_linear_bgr", image_bgr),
              "image_norm_srgb": normalized_input,
              "mask": mask, "instance_mask": INSTANCE_PALETTE[ids],
              "instance_ids": ids, "region_ids": region_ids,
              "boundary_mask": boundary.astype(np.uint8) * 255,
              "pattern_mask": pattern.astype(np.uint8) * 255}
    for name, relative in paths.items():
        write_png(output / relative, images[name])

    tiles = []
    for color_id in np.unique(ids):
        area = int((ids == color_id).sum())
        category = ("black" if int(color_id) in known_black_ids else
                    "black" if scene_type == "illumination" and color_id == meta.get("ordinary_black_id") else
                    "gray" if scene_type == "illumination" and color_id == meta.get("ordinary_gray_id") else
                    "black" if scene_type == "black_gray" and color_id == 1 else
                    "gray" if scene_type == "black_gray" else
                    "brown" if scene_type == "brown_gray" and color_id == 1 else
                    "gray" if scene_type == "brown_gray" else
                    "pattern" if pattern.any() else "color")
        if label_transform is not None:
            category = categories.get(color_id, "color")
            if color_id == pattern_group_id:
                category = "pattern"
        tiles.append({"color_id": int(color_id), "instance_id": int(color_id),
                      "region_id": int(color_id), "color_category": category,
                      "role": "target" if np.any(mask[ids == color_id]) else "non_target",
                      "area_pixels": area})
    selected_id = int(ids[mask > 0][0]) if np.any(mask) else int(np.unique(ids)[0])
    gt_tile = next((i for i, tile in enumerate(tiles)
                    if tile["color_id"] == selected_id), 0)
    label_flag = ({"contains_black_gray": int(bool(known_black_ids))}
                  if label_transform is None else
                  {"contains_neutral": int(any(tile["color_category"] == "neutral" for tile in tiles))})
    return {"sample": sample, "split": "train", **paths,
            "tile_count": len(tiles), "gt_tile": gt_tile,
            "gt_fraction": float((mask > 0).mean()),
            "tiles": json.dumps(tiles, separators=(",", ":")),
            "scene_type": scene_type, "motif_size": meta.get("motif_size", ""),
            "pattern_shape": meta.get("pattern_shape", ""),
            "source_sample": meta.get("source_sample", sample),
            "brown_gray_uv_distance": meta.get("brown_gray_uv_distance", ""),
            "brown_rgb": json.dumps(meta.get("brown_rgb", [])),
            "gray_rgb": json.dumps(meta.get("gray_rgb", [])),
            "lighting": json.dumps(meta["lighting"], separators=(",", ":")),
            **label_flag}


def make_jobs(count: int, seed: int, source_rows, source_v4: Path, output: Path):
    scene_types = (("illumination",) * 6 + ("black_gray",) +
                   ("brown_gray",) * 2 + ("pattern",) * 3)
    black_gray_example_count = 0
    for index in range(1, count + 1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        scene_type = scene_types[(index - 1) % len(scene_types)]
        source_row = None
        add_band = False
        if scene_type == "illumination":
            source_row = source_rows[int(rng.integers(len(source_rows)))]
            add_band = bool(rng.random() < 0.25)
        has_black_gray = scene_type == "black_gray" or add_band
        boundary_case = None
        if has_black_gray:
            black_gray_example_count += 1
            boundary_case = black_gray_example_count % 4 == 0
        yield (index, scene_type, rng.bit_generator.state, source_row, add_band,
               boundary_case, source_v4, output)


def generate(output: Path, count: int, seed: int, source_v4: Path,
             workers: int = 1, *, label_transform=None, sample_prefix="addv6"):
    folders = ("images_linear", "images_norm_srgb", "masks", "instances",
               "instance_ids", "region_ids", "boundary_masks", "pattern_masks")
    for folder in folders:
        (output / folder).mkdir(parents=True)
    fields = ("sample", "split", "image_linear", "image_norm_srgb", "mask",
              "instance_mask", "instance_ids", "region_ids", "boundary_mask", "pattern_mask",
              "tile_count", "gt_tile", "gt_fraction", "tiles",
              "scene_type", "motif_size", "pattern_shape", "source_sample", "brown_gray_uv_distance",
              "brown_rgb", "gray_rgb", "lighting")
    fields += ("contains_black_gray" if label_transform is None else "contains_neutral",)
    source_rows = read_source_rows(source_v4 / "manifest.csv", include_tiles=label_transform is not None)
    process_sample = partial(generate_sample, label_transform=label_transform,
                             sample_prefix=sample_prefix)
    if not source_rows:
        raise ValueError(f"No training rows found in {source_v4 / 'manifest.csv'}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    rows = []
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        jobs = make_jobs(count, seed, source_rows, source_v4, output)
        if workers == 1:
            generated_rows = map(process_sample, jobs)
            for index, row in enumerate(generated_rows, start=1):
                writer.writerow(row)
                rows.append(row)
                if index % 1000 == 0 or index == count:
                    print(f"Generated {index:,}/{count:,}", flush=True)
        else:
            with multiprocessing.Pool(processes=workers) as pool:
                generated_rows = pool.imap(process_sample, jobs, chunksize=8)
                for index, row in enumerate(generated_rows, start=1):
                    writer.writerow(row)
                    rows.append(row)
                    if index % 1000 == 0 or index == count:
                        print(f"Generated {index:,}/{count:,}", flush=True)
    make_preview(output, rows[:10])
    metadata = {
        "generator_version": "illumination_gray_brown_pattern_v4_pattern_group_id",
        "count": count, "seed": seed, "width": WIDTH, "height": HEIGHT,
        "scene_types": {"illumination": "v1_addv4 scene; one quarter receive an added black-gray band; all scenes use the dark-neutral threshold",
                         "black_gray": "dedicated black-gray scene; black receives no highlight",
                         "brown_gray": "brown-gray pair under shared illumination; near-neutral pixels below Y=25 receive black IDs",
                         "pattern": "whole pattern_mask area uses one fresh instance ID; IDs outside it are preserved"},
        "scene_type_counts": {kind: sum(1 for row in rows if row["scene_type"] == kind)
                              for kind in ("illumination", "black_gray", "brown_gray", "pattern")},
        "training_columns": ["image_norm_srgb", "instance_ids", "pattern_mask"],
        "black_gray_rule": "near-neutral pixels with linear RGB mean Y <25 receive black IDs across all scene types; achromatic black-gray samples use a fixed 24.5 boundary",
    }
    if label_transform is None:
        metadata["black_gray_example_count"] = sum(row["contains_black_gray"] for row in rows)
    else:
        metadata.update(
            generator_version="addv7_shared_black_gray_id",
            source_manifest=str((source_v4 / "manifest.csv").resolve()),
            scene_types={
                "illumination": "v1_addv4 scene with optional black-gray band",
                "black_gray": "two luminance ranges sharing one neutral ID",
                "brown_gray": "brown and neutral under shared illumination",
                "pattern": "one fresh instance ID for the entire pattern mask",
            },
            black_gray_rule="Known black and gray regions share one neutral ID per image regardless of luminance.",
            neutral_example_count=sum(row["contains_neutral"] for row in rows),
        )
    (output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-v4", type=Path,
                        default=HERE.parent / "v1_addv4" / "generated_full")
    parser.add_argument("--output", type=Path, default=HERE / "generated_preview_v2")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--workers", type=int, default=1,
                        help="number of parallel sample-generation workers")
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0 or args.workers < 1:
        parser.error("count and workers must be positive; seed must be nonnegative")
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(args.output, args.count, args.seed, args.source_v4.resolve(), args.workers)


if __name__ == "__main__":
    main()
