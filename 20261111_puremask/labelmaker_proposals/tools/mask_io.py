#!/usr/bin/env python3
"""Convert reviewed tool exports into categorical masks without resizing.

Dependencies: numpy, Pillow. No segmentation model or annotation GUI required.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TYPES = {"uniform_color": 1, "repeated_pattern": 2}


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def resolve(base, path):
    p = Path(path)
    return p if p.is_absolute() else base / p


def read_rgb(path):
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(26)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Expected a valid PNG mask: {path}")
    bit_depth, color_type = struct.unpack(">BB", header[24:26])
    if bit_depth > 8:
        raise ValueError(f"Mask PNG bit depth {bit_depth} is unsupported; export an 8-bit mask: {path}")
    with Image.open(path) as im:
        if im.format != "PNG":
            raise ValueError(f"Use lossless PNG for masks: {path}")
        if "A" in im.getbands() or "transparency" in im.info:
            alpha = np.asarray(im.convert("RGBA"))[..., 3]
            if np.any(alpha != 255):
                raise ValueError(f"Mask must be fully opaque; flatten on black first: {path}")
        if im.mode not in {"1", "L", "P", "RGB", "RGBA", "LA"}:
            raise ValueError(f"Expected 8-bit or 1-bit mask, got {im.mode}: {path}")
        return np.asarray(im.convert("RGB"))


def read_gray(path):
    rgb = read_rgb(path)
    if not np.all(rgb == rgb[..., :1]):
        raise ValueError(f"Colored mask: use colors/extract-color, not grayscale conversion: {path}")
    return rgb[..., 0]


def read_binary(path, shape):
    a = read_gray(path)
    if a.shape != shape:
        raise ValueError(f"Mask size {a.shape} != image size {shape}: {path}")
    if not np.isin(a, [0, 255]).all():
        raise ValueError(f"Mask contains gray values; review and explicitly threshold it: {path}")
    return a == 255


def save_binary(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def export_masks(config, config_dir, out):
    if config.get("review_status") not in {"accepted", "synthetic_demo"}:
        raise ValueError("Set review_status=accepted only after human review, or synthetic_demo for examples")
    if not isinstance(config.get("full_image_reviewed", False), bool):
        raise ValueError("full_image_reviewed must be a JSON boolean")
    if out.exists() or out.is_symlink():
        raise ValueError(f"Output already exists; choose a new output directory: {out}")
    image_path = resolve(config_dir, config["image"])
    with image_path.open("rb") as f:
        header = f.read(26)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes([8, 2]):
        raise ValueError("Annotation image must be an 8-bit RGB PNG (IHDR bit depth 8, color type 2)")
    with Image.open(image_path) as im:
        if im.mode != "RGB" or im.format != "PNG":
            raise ValueError("image must be the unchanged 8-bit RGB annotation PNG; keep original input separately")
        reference = np.asarray(im).copy()
    shape = reference.shape[:2]
    reviewed = np.full(shape, config.get("full_image_reviewed", False), dtype=bool)
    if config.get("reviewed_mask"):
        reviewed |= read_binary(resolve(config_dir, config["reviewed_mask"]), shape)
    ignored = np.zeros(shape, dtype=bool)
    if config.get("ignore_mask"):
        ignored |= read_binary(resolve(config_dir, config["ignore_mask"]), shape)
    regions, occupied = [], np.zeros(shape, dtype=bool)
    ids = set()
    for spec in config.get("regions", []):
        rid = spec["region_id"]
        if type(rid) is not int or not 1 <= rid <= 65534 or rid in ids:
            raise ValueError("region_id must be unique integer 1..65534")
        if spec["type"] not in TYPES:
            raise ValueError(f"Unsupported region type: {spec['type']}")
        ids.add(rid)
        mask = read_binary(resolve(config_dir, spec["mask"]), shape) & ~ignored
        if not mask.any():
            raise ValueError(f"Region {rid} is empty after ignore; review/remove it explicitly")
        if np.any(mask & occupied):
            raise ValueError(f"Foreground regions overlap at region {rid}; resolve ownership before export")
        occupied |= mask
        reviewed |= mask
        regions.append((spec, mask))
    # Ignore is an explicit loss-mask override; it may cover ambiguous parts of any region.
    reviewed &= ~ignored
    semantic = np.full(shape, 255, dtype=np.uint8)
    semantic[reviewed] = 0
    instances = np.zeros(shape, dtype=np.uint16)
    for spec, mask in regions:
        semantic[mask] = TYPES[spec["type"]]
        instances[mask] = spec["region_id"]
    binary = semantic.copy()
    binary[semantic == 2] = 1
    overlay = reference.copy()
    for value, color in [(1, [32, 220, 80]), (2, [60, 130, 255])]:
        chosen = semantic == value
        overlay[chosen] = (0.55 * reference[chosen] + 0.45 * np.array(color)).astype(np.uint8)
    # Sparse magenta hatching makes ignored pixels distinguishable from background.
    yy, xx = np.indices(shape)
    hatch = (semantic == 255) & ((yy + xx) % 12 < 2)
    overlay[hatch] = (0.45 * reference[hatch] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    out.mkdir(parents=True)
    Image.fromarray(semantic).save(out / "semantic.png")
    Image.fromarray(binary).save(out / "binary.png")
    save_binary(out / "valid.png", reviewed)
    save_binary(out / "foreground_preview.png", occupied)
    Image.fromarray(instances).save(out / "region_ids.png")
    Image.fromarray(overlay).save(out / "overlay.png")
    delivered = []
    (out / "regions").mkdir()
    for spec, mask in regions:
        filename = f"regions/r{spec['region_id']:04d}.png"
        save_binary(out / filename, mask)
        delivered.append({**spec, "source_mask": str(resolve(config_dir, spec["mask"]).resolve()),
                          "mask": filename, "area_pixels": int(mask.sum())})
    json_write(out / "regions.json", {**config, "image": str(image_path.resolve()),
                                      "image_height": shape[0], "image_width": shape[1],
                                      "regions": delivered, "mask_coordinate_system": "annotation_image_pixels",
                                      "training_allowed": config["review_status"] == "accepted"})
    unique, counts = np.unique(semantic, return_counts=True)
    report = {"sample_id": config["sample_id"], "shape_hw": list(shape),
              "semantic_values_and_counts": dict(zip(map(str, unique.tolist()), counts.tolist())),
              "valid_pixels": int(reviewed.sum()), "ignore_pixels": int((~reviewed).sum()),
              "region_count": len(regions), "review_status": config["review_status"],
              "training_allowed": config["review_status"] == "accepted",
              "checks": "dimensions, opaque binary region PNGs, explicit overlap handling, valid/ignore consistency"}
    json_write(out / "quality_report.json", report)
    print(json.dumps(report, ensure_ascii=False))


def labelme_bundle(args):
    source = args.input.resolve()
    obj = json_read(source)
    out = args.out
    if out.exists() or out.is_symlink():
        raise ValueError(f"Output exists: {out}")
    image_path = args.image.resolve()
    with Image.open(image_path) as im:
        if im.size != (obj["imageWidth"], obj["imageHeight"]):
            raise ValueError("Labelme JSON dimensions do not match annotation image")
        size = im.size
    specs, masks, other, ignored = [], [], np.zeros(size[::-1], bool), np.zeros(size[::-1], bool)
    for i, s in enumerate(obj["shapes"]):
        label = s["label"]
        if label not in {*TYPES, "other", "ignore"}:
            raise ValueError(f"Unknown Labelme label: {label}")
        kind = s.get("shape_type") or "polygon"
        if kind not in {"polygon", "rectangle", "mask"}:
            raise ValueError("Adapter supports polygon/rectangle/base64 mask only; no silent skipping")
        pts = np.asarray(s["points"], dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
            raise ValueError("Invalid polygon coordinates")
        if len(pts) < (3 if kind == "polygon" else 2) or (kind in {"rectangle", "mask"} and len(pts) != 2):
            raise ValueError("Invalid point count")
        if np.any(pts < 0) or np.any(pts[:, 0] >= size[0]) or np.any(pts[:, 1] >= size[1]):
            raise ValueError("Out-of-bounds coordinates; verify image geometry before export")
        canvas = Image.new("L", size, 0)
        points = [tuple(p) for p in pts.tolist()]
        draw = ImageDraw.Draw(canvas)
        if kind == "mask":
            if not isinstance(s.get("mask"), str):
                raise ValueError("Labelme mask must be a base64 encoded binary image")
            with Image.open(io.BytesIO(base64.b64decode(s["mask"]))) as patch_image:
                patch = np.asarray(patch_image)
            if patch.ndim != 2 or not np.isin(patch, [0, 1, 255]).all():
                raise ValueError("Expected a binary 2D Labelme mask patch")
            (x1, y1), (x2, y2) = np.rint(pts).astype(int)
            if np.array_equal(pts, np.trunc(pts)) and patch.shape != (y2 - y1 + 1, x2 - x1 + 1):
                raise ValueError("Labelme integer mask extent does not match decoded patch")
            h, w = patch.shape
            if x1 < 0 or y1 < 0 or x1 + w > size[0] or y1 + h > size[1]:
                raise ValueError("Labelme mask patch outside annotation image")
            mask = np.zeros(size[::-1], dtype=bool)
            mask[y1:y1+h, x1:x1+w] = patch != 0
        elif kind == "polygon":
            draw.polygon(points, fill=255)
        else:
            points = [(float(pts[:, 0].min()), float(pts[:, 1].min())),
                      (float(pts[:, 0].max()), float(pts[:, 1].max()))]
            draw.rectangle(points, fill=255)
        if kind != "mask":
            mask = np.asarray(canvas) == 255
        if label == "ignore":
            ignored |= mask
        elif label == "other":
            other |= mask
        else:
            rid = len(specs) + 1
            specs.append({"region_id": rid, "type": label, "mask": f"r{rid:04d}.png",
                          "similarity_group_id": s.get("group_id"), "source_shape_index": i,
                          "source_method": f"labelme_{kind}"})
            masks.append(mask)
    foreground = np.zeros(size[::-1], dtype=bool)
    for m in masks:
        if np.any(foreground & m & ~ignored):
            raise ValueError("Labelme foreground polygons overlap; edit before conversion")
        foreground |= m
    if np.any(other & foreground & ~ignored):
        raise ValueError("Labelme other and foreground overlap; resolve conflicting labels")
    out.mkdir(parents=True)
    for spec, mask in zip(specs, masks):
        save_binary(out / spec["mask"], mask)
    save_binary(out / "reviewed.png", other)
    save_binary(out / "ignore.png", ignored)
    config = {"sample_id": source.stem, "image": str(image_path), "source_annotation": str(source),
              "protocol_version": "puremask-tools-v2", "review_status": args.review_status,
              "full_image_reviewed": args.full_review, "reviewed_mask": "reviewed.png",
              "ignore_mask": "ignore.png", "regions": specs}
    json_write(out / "manifest.json", config)
    print(out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    assemble = sub.add_parser("assemble", help="binary region PNGs + review manifest -> training masks")
    assemble.add_argument("manifest", type=Path)
    assemble.add_argument("--out", type=Path, required=True)
    lm = sub.add_parser("labelme", help="polygon/rectangle/base64 mask JSON -> region PNG bundle, then assemble")
    lm.add_argument("input", type=Path)
    lm.add_argument("--image", type=Path, required=True)
    lm.add_argument("--out", type=Path, required=True)
    lm.add_argument("--review-status", choices=["accepted", "synthetic_demo"], required=True)
    lm.add_argument("--full-review", action="store_true", help="all unmarked pixels were inspected and are other")
    colors = sub.add_parser("colors", help="list exact RGB values in a CVAT/palette mask")
    colors.add_argument("input", type=Path)
    extract = sub.add_parser("extract-color", help="exact palette/object color -> one binary region PNG")
    extract.add_argument("input", type=Path)
    extract.add_argument("--rgb", type=int, nargs=3, required=True)
    extract.add_argument("--out", type=Path, required=True)
    threshold = sub.add_parser("threshold", help="explicitly binarize a reviewed grayscale export")
    threshold.add_argument("input", type=Path)
    threshold.add_argument("--value", type=int, required=True)
    threshold.add_argument("--out", type=Path, required=True)
    threshold.add_argument("--reviewed", action="store_true", help="the selection image was fully reviewed; otherwise this is only a candidate")
    args = parser.parse_args()
    try:
        if args.command == "assemble":
            export_masks(json_read(args.manifest), args.manifest.resolve().parent, args.out)
        elif args.command == "labelme":
            labelme_bundle(args)
        elif args.command == "colors":
            values, counts = np.unique(read_rgb(args.input).reshape(-1, 3), axis=0, return_counts=True)
            print(json.dumps([{"rgb": v.tolist(), "pixels": int(n)} for v, n in zip(values, counts)]))
        else:
            if args.out.exists() or args.out.is_symlink():
                raise ValueError(f"Refusing to overwrite {args.out}")
            if args.command == "extract-color":
                if not all(0 <= v <= 255 for v in args.rgb):
                    raise ValueError("RGB values must be 0..255")
                mask = np.all(read_rgb(args.input) == args.rgb, axis=-1)
                if not mask.any():
                    raise ValueError("Selected color is absent; check actual palette values")
            else:
                if not 1 <= args.value <= 255:
                    raise ValueError("Threshold must be 1..255")
                mask = read_gray(args.input) >= args.value
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_binary(args.out, mask)
            if args.command == "threshold" and not args.reviewed:
                print("candidate only: this file does not define reviewed background or training validity", flush=True)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"mask_io: {exc}\n")


if __name__ == "__main__":
    main()
