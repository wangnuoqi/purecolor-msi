"""Evaluate the RGB-only checkpoint and render input/GT/RGB test triptychs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from maskpred.comparison import image_scores, overlay, write_csv
from maskpred.data import PairDataset
from maskpred.engine import canonical_hash, load_checkpoint, protocol
from maskpred.features import valid_pixels
from maskpred.objectives import Metrics


def run_rgb_test(checkpoint, output, device=None, batch_size=4, workers=4):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    model, cfg, ck, device = load_checkpoint(checkpoint, device)
    if ck.get("variant") != "rgb":
        raise ValueError(f"Expected an RGB-only checkpoint, got {ck.get('variant')!r}")
    current = protocol(cfg, "rgb", execution=ck.get("execution"))
    fingerprint = canonical_hash({k: v for k, v in current.items() if k != "variant"})
    if fingerprint != ck["protocol_hash"]:
        raise ValueError("Checkpoint dataset/config differs from the current test protocol")

    dataset = PairDataset(cfg.split_csv, "test", cfg.seed, augment=False)
    output.mkdir(parents=True, exist_ok=True)
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    rows = []
    metrics = Metrics()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False)
    model.eval()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="RGB-only test", unit="batch", dynamic_ncols=True):
            rgb = batch["rgb"].to(device)
            target = batch["target"].to(device)
            valid = valid_pixels(rgb, cfg.input_color_space)
            logits = model(rgb)
            metrics.update(logits, target, valid, cfg.threshold)
            pred = ((logits.sigmoid() >= cfg.threshold) & valid)[:, 0].cpu().numpy()
            truth = (target[:, 0] > 0.5).cpu().numpy()
            validity = valid[:, 0].cpu().numpy()
            offset = len(rows)
            for index in range(len(pred)):
                sample = batch["sample"][index]
                dataset_row = dataset.rows[offset + index]
                if sample != dataset_row["sample"]:
                    raise ValueError("Test sample order changed while evaluating")
                score = image_scores(pred[index], truth[index], validity[index])
                filename = f"{offset + index:05d}.png"
                Image.fromarray(pred[index].astype(np.uint8) * 255).save(prediction_dir / filename)
                rows.append({
                    "index": offset + index,
                    "sample": sample,
                    "image": dataset_row["image"],
                    "mask": dataset_row["mask"],
                    "prediction": f"predictions/{filename}",
                    **score,
                })

    write_csv(output / "per_image_metrics.csv", rows)
    result = {
        "model": "rgb",
        **metrics.compute(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_epoch": ck.get("epoch"),
        "split_csv": cfg.split_csv,
        "input_color_space": cfg.input_color_space,
        "threshold": cfg.threshold,
        "protocol_hash": fingerprint,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "metadata.json").write_text(json.dumps({
        "samples": len(dataset),
        "split_csv": cfg.split_csv,
        "input_color_space": cfg.input_color_space,
        "protocol_hash": fingerprint,
        "config": cfg.normalized(),
    }, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return output


def render_rgb_triptychs(result_dir, alpha=0.3):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    root = Path(result_dir).resolve()
    metadata = json.loads((root / "metadata.json").read_text())
    dataset = PairDataset(metadata["split_csv"], "test", metadata["config"]["seed"], augment=False)
    with (root / "per_image_metrics.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(dataset) or len(rows) != metadata["samples"]:
        raise ValueError("Cached predictions do not match the test split")

    output = root / "visualizations"
    output.mkdir(exist_ok=True)
    with Image.open(dataset.csv.parent / dataset.rows[0]["image"]) as source:
        icc_profile = source.info.get("icc_profile")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    index_rows = []
    for i, row in enumerate(tqdm(rows, desc="RGB triptych visualization", unit="image", dynamic_ncols=True)):
        item = dataset[i]
        if row["sample"] != item["sample"]:
            raise ValueError("Cached test order differs from the split CSV")
        rgb = np.rint(item["rgb"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        valid = valid_pixels(item["rgb"][None], metadata["input_color_space"])[0, 0].numpy()
        truth = (item["target"][0].numpy() > 0.5) & valid
        with Image.open(root / row["prediction"]) as image:
            pred = np.asarray(image) > 0
        if pred.shape != valid.shape:
            raise ValueError(f"Prediction dimensions differ for {row['sample']}")

        panels = [rgb, overlay(rgb, truth, alpha), overlay(rgb, pred & valid, alpha)]
        titles = ["Input", "GT", "RGB prediction"]
        subtitles = ["", "Green: labeled pure region", "Green: predicted pure region"]
        h, w = rgb.shape[:2]
        canvas = Image.new("RGB", (3 * w + 4 * 10, h + 100), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 5), f"Sample: {row['sample']}", font=font, fill="black")
        for j, panel in enumerate(panels):
            x = 10 + j * (w + 10)
            draw.text((x, 32), titles[j], font=font, fill="black")
            canvas.paste(Image.fromarray(panel), (x, 58))
            draw.text((x, h + 65), subtitles[j], font=font, fill="black")
        filename = f"{i:05d}.png"
        canvas.save(output / filename, icc_profile=icc_profile)
        index_rows.append({"file": filename, "sample": row["sample"]})
    write_csv(output / "index.csv", index_rows)
    return output


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=base / "runs/v2_dngpreview_display_p3/rgb/best.pt")
    parser.add_argument("--output", type=Path,
                        default=base / "runs/v2_dngpreview_display_p3/rgb/test_dngpreview")
    parser.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.3)
    args = parser.parse_args()
    output = run_rgb_test(args.checkpoint, args.output, args.device, args.batch_size, args.workers)
    print(f"RGB-only triptychs: {render_rgb_triptychs(output, args.alpha)}", flush=True)


if __name__ == "__main__":
    main()
