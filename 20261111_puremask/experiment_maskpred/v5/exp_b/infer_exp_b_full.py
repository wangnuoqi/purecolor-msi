"""Full-image Exp-B color grouping and >=10% area visualization."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import Executor
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
import torch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from uv_residual import ARCHITECTURE, UVResidualMLP, pixel_uv


def cluster_relations(probabilities, same_probability=0.5):
    """Cluster an all-pixel same-color matrix with average linkage."""
    count = len(probabilities)
    if count == 0:
        return np.zeros(0, dtype=np.int32)
    if count == 1:
        return np.ones(1, dtype=np.int32)
    distances = 1.0 - (probabilities + probabilities.T) * 0.5
    np.fill_diagonal(distances, 0.0)
    tree = linkage(squareform(distances.clip(0, 1), checks=False), method="average")
    labels = fcluster(tree, t=1.0 - same_probability, criterion="distance")
    groups, sizes = np.unique(labels, return_counts=True)
    ordering = sorted(zip(groups, sizes), key=lambda pair: (-pair[1], pair[0]))
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for display_id, (label, _) in enumerate(ordering, 1):
        lookup[label] = display_id
    return lookup[labels]


@torch.inference_mode()
def infer_full_probabilities(model, uv, chunk=128):
    """Compute the full-image pair probabilities in query-row chunks."""
    embeddings = model.embedding(uv).flatten(2).transpose(1, 2)[0]
    count = embeddings.shape[0]
    probabilities = np.empty((count, count), dtype=np.float32)
    for start in range(0, count, chunk):
        scores = model.pair_logits(embeddings[start:start + chunk, None], embeddings[None])
        probabilities[start:start + chunk] = scores.float().sigmoid().cpu().numpy()
    return probabilities


@torch.inference_mode()
def infer_full_groups(model, uv, chunk=128, same_probability=0.5,
                      cluster_executor: Executor | None = None):
    """Return group IDs, or a future for them when clustering is queued."""
    probabilities = infer_full_probabilities(model, uv, chunk)
    if cluster_executor is None:
        labels = cluster_relations(probabilities, same_probability)
        return labels.reshape(uv.shape[-2:])
    return cluster_executor.submit(
        _cluster_and_reshape, probabilities, same_probability, uv.shape[-2:])


def _cluster_and_reshape(probabilities, same_probability, shape):
    return cluster_relations(probabilities, same_probability).reshape(shape)


def colorize_groups(base, labels, selected):
    """Tint all groups; selected groups use the same stable group colors."""
    colored = base.astype(np.float32).copy()
    for group in np.unique(labels):
        if group <= 0:
            continue
        hue = ((int(group) - 1) * 0.61803398875 + 0.08) % 1.0
        import colorsys
        tint = np.asarray(colorsys.hsv_to_rgb(hue, 0.75, 0.95), dtype=np.float32) * 255
        support = labels == group
        colored[support] = 0.55 * colored[support] + 0.45 * tint
    return np.rint(colored).clip(0, 255).astype(np.uint8)


def selected_overlay(base, selected):
    result = base.astype(np.float32).copy()
    result[selected] = 0.55 * result[selected] + 0.45 * np.asarray([178, 232, 178])
    return np.rint(result).clip(0, 255).astype(np.uint8)


def connected_components_by_color(labels):
    """Give each spatially connected piece its own ID, even within one color group."""
    components = np.zeros(labels.shape, dtype=np.int32)
    component_to_group = {}
    component_id = 0
    for group_id in np.unique(labels):
        if group_id <= 0:
            continue
        count, local = cv2.connectedComponents((labels == group_id).astype(np.uint8), connectivity=4)
        for local_id in range(1, count):
            component_id += 1
            components[local == local_id] = component_id
            component_to_group[component_id] = int(group_id)
    return components, component_to_group


def colorize_components(base, component_ids):
    colored = base.astype(np.float32).copy()
    for component_id in np.unique(component_ids):
        if component_id <= 0:
            continue
        hue = ((int(component_id) - 1) * 0.61803398875 + 0.08) % 1.0
        import colorsys
        tint = np.asarray(colorsys.hsv_to_rgb(hue, 0.78, 0.98), dtype=np.float32) * 255
        support = component_ids == component_id
        colored[support] = 0.45 * colored[support] + 0.55 * tint
    return np.rint(colored).clip(0, 255).astype(np.uint8)


def colorize_selected_components(base, component_ids, selected_components):
    """Use a distinct color for each selected spatial region."""
    colored = base.astype(np.float32).copy()
    for component_id in selected_components:
        hue = ((int(component_id) - 1) * 0.61803398875 + 0.08) % 1.0
        import colorsys
        tint = np.asarray(colorsys.hsv_to_rgb(hue, 0.88, 1.0), dtype=np.float32) * 255
        support = component_ids == component_id
        colored[support] = 0.25 * colored[support] + 0.75 * tint
    return np.rint(colored).clip(0, 255).astype(np.uint8)


def render_comparison(base, labels, component_ids, component_to_group, selected,
                      selected_components, output, stem, threshold_percent):
    groups = np.unique(labels[labels > 0])
    uv_view = colorize_groups(base, labels, selected)
    component_view = colorize_components(base, component_ids)
    selected_view = colorize_selected_components(base, component_ids, selected_components)
    h, w = labels.shape
    canvas = Image.new("RGB", (4 * w, h + 24), "white")
    draw = ImageDraw.Draw(canvas)
    panels = (base, uv_view, component_view, selected_view)
    titles = ("Input", "UV", "Regions", f">={threshold_percent:g}%")
    for index, (title, panel) in enumerate(zip(titles, panels)):
        canvas.paste(Image.fromarray(panel), (index * w, 24))
        draw.text((index * w + 2, 2), title, fill="black")
    # Number each separate component; disconnected pieces of one color group remain distinguishable.
    for component_id in selected_components:
        ys, xs = np.where(component_ids == component_id)
        if len(xs):
            x, y = int(np.median(xs)) + 3 * w, int(np.median(ys)) + 24
            draw.text((x, y), str(component_id), fill="white", stroke_width=1, stroke_fill="black")
    canvas.save(output / "comparison" / f"{stem}.png")


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=root / "runs/exp-b-addv3-id-sampled/best.pt")
    parser.add_argument("--input", type=Path, default=root / "../../../data/v3/norm_srgb_v2")
    parser.add_argument("--display", type=Path, default=root / "../../../data/v3/jpg")
    parser.add_argument("--output", type=Path, default=root / "results/v3_norm_srgb_v2_full_10pct_final_colors")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--same-probability", type=float, default=0.5)
    parser.add_argument("--area-percent", type=float, default=10.0)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 < args.same_probability < 1:
        parser.error("same-probability must lie in (0,1)")
    if not 0 < args.area_percent <= 100:
        parser.error("area-percent must lie in (0,100]")
    payload = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected the V5 symmetric relation checkpoint")
    cfg = checkpoint["config"]
    model = UVResidualMLP(cfg["embedding_dim"], cfg["hidden"], cfg.get("reference_count", 64))
    model.load_state_dict(checkpoint["uv_model"])
    device = torch.device(args.device)
    model.to(device).eval()
    paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f"No images found in {args.input}")
    missing_display = [path.name for path in paths if not (args.display / f"{path.stem}.jpg").is_file()]
    args.output.mkdir(parents=True, exist_ok=False)
    for directory in ("comparison", "color_groups", "selected_masks", "selected_overlays"):
        (args.output / directory).mkdir()
    (args.output / "uv_checkpoint_snapshot.pt").write_bytes(payload)
    rows = []
    for path in tqdm(paths, desc=f"Exp-B full-image epoch {checkpoint['epoch']}"):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB")).copy()
        display_path = args.display / f"{path.stem}.jpg"
        if display_path.is_file():
            with Image.open(display_path) as image:
                base = np.asarray(image.convert("RGB")).copy()
            display_source = "jpg"
        else:
            base = rgb.copy()
            display_source = "input_fallback"
        if base.shape != rgb.shape:
            raise ValueError(f"JPG/input shape mismatch: {path.stem}")
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255.0
        labels = infer_full_groups(model, pixel_uv(x, cfg["input_color_space"]), args.chunk, args.same_probability)
        total = labels.size
        component_ids, component_to_group = connected_components_by_color(labels)
        component_ids_present, component_counts = np.unique(component_ids[component_ids > 0], return_counts=True)
        min_pixels = args.area_percent / 100.0 * total
        selected_components = component_ids_present[component_counts >= min_pixels]
        selected = np.isin(component_ids, selected_components)
        overlay = selected_overlay(base, selected)
        Image.fromarray((selected.astype(np.uint8) * 255)).save(args.output / "selected_masks" / f"{path.stem}.png")
        Image.fromarray(overlay).save(args.output / "selected_overlays" / f"{path.stem}.png")
        np.savez_compressed(args.output / "color_groups" / f"{path.stem}.npz",
                            color_ids=labels, component_ids=component_ids)
        render_comparison(base, labels, component_ids, component_to_group, selected,
                          selected_components, args.output, path.stem, args.area_percent)
        rows.append({
            "sample": path.name,
            "display_source": display_source,
            "image_pixels": int(total),
            "color_groups": int(len(np.unique(labels[labels > 0]))),
            "area_threshold_pixels": int(np.ceil(min_pixels)),
            "connected_regions": int(len(component_ids_present)),
            "selected_component_ids": ";".join(map(str, selected_components.tolist())),
            "selected_color_group_ids": ";".join(map(str, sorted({component_to_group[int(i)] for i in selected_components}))),
            "selected_components": int(len(selected_components)),
            "selected_pixels": int(selected.sum()),
            "selected_image_percent": float(100 * selected.mean()),
        })
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "epoch": checkpoint["epoch"],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
        "input": str(args.input.resolve()),
        "images": len(rows),
        "missing_display_jpgs": len(missing_display),
        "grouping": "all full-image pixel pairs; average-linkage color groups, then 4-connected components per group; no D candidate filtering",
        "same_probability": args.same_probability,
        "area_threshold_percent": args.area_percent,
        "area_threshold_rule": "retain every individual 4-connected component whose pixels >= area_threshold_percent * H * W",
        "component_note": "Disconnected regions assigned to the same UV color group are displayed and numbered separately.",
        "relation_validation": checkpoint.get("relation_validation"),
        "mean_color_groups": float(np.mean([row["color_groups"] for row in rows])),
        "mean_connected_regions": float(np.mean([row["connected_regions"] for row in rows])),
        "mean_selected_components": float(np.mean([row["selected_components"] for row in rows])),
        "mean_selected_image_percent": float(np.mean([row["selected_image_percent"] for row in rows])),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
