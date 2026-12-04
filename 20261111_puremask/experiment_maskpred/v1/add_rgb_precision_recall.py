"""Add pixel precision and recall to an existing RGB-only cached test result."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from maskpred.data import PairDataset
from maskpred.features import valid_pixels


def precision_recall(pred, truth):
    tp = int(np.count_nonzero(pred & truth))
    pred_count = int(np.count_nonzero(pred))
    gt_count = int(np.count_nonzero(truth))
    precision = tp / pred_count if pred_count else (1.0 if not gt_count else 0.0)
    recall = tp / gt_count if gt_count else (1.0 if not pred_count else 0.0)
    return precision, recall, tp, pred_count - tp, gt_count - tp


def update_result(root):
    root = Path(root).resolve()
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    dataset = PairDataset(metadata["split_csv"], "test", augment=False)
    csv_path = root / "per_image_metrics.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(dataset) or len(rows) != metadata["samples"]:
        raise ValueError("Cached result count differs from the test split")

    total_tp = total_fp = total_fn = 0
    for index, row in enumerate(tqdm(rows, desc="Precision/Recall", unit="image")):
        item = dataset[index]
        if item["sample"] != row["sample"]:
            raise ValueError(f"Sample order differs at row {index}")
        valid = valid_pixels(item["rgb"][None], metadata["input_color_space"])[0, 0].numpy()
        truth = (item["target"][0].numpy() > 0.5) & valid
        with Image.open(root / row["prediction"]) as image:
            pred = (np.asarray(image.convert("L")) > 0) & valid
        if pred.shape != truth.shape:
            raise ValueError(f"Image shape differs for {row['sample']}")
        precision, recall, tp, fp, fn = precision_recall(pred, truth)
        union = tp + fp + fn
        iou = tp / union if union else 1.0
        if not np.isclose(iou, float(row["iou"]), atol=1e-8, rtol=0):
            raise ValueError(f"Cached IoU differs for {row['sample']}")
        row["precision"] = precision
        row["recall"] = recall
        row["fp_area_pct"] = fp / int(valid.sum()) * 100
        row["fn_area_pct"] = fn / int(valid.sum()) * 100
        total_tp += tp
        total_fp += fp
        total_fn += fn

    summary = {
        "precision_macro": float(np.mean([float(row["precision"]) for row in rows])),
        "recall_macro": float(np.mean([float(row["recall"]) for row in rows])),
        "fp_area_pct_macro": float(np.mean([float(row["fp_area_pct"]) for row in rows])),
        "fn_area_pct_macro": float(np.mean([float(row["fn_area_pct"]) for row in rows])),
        "precision_micro": total_tp / (total_tp + total_fp),
        "recall_micro": total_tp / (total_tp + total_fn),
    }
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(summary)

    csv_tmp = csv_path.with_suffix(".csv.tmp")
    metrics_tmp = metrics_path.with_suffix(".json.tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics_tmp.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    os.replace(csv_tmp, csv_path)
    os.replace(metrics_tmp, metrics_path)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(update_result(args.result_dir), indent=2))
