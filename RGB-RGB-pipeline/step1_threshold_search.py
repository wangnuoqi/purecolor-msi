#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

_CACHE_ROOT = Path("/mnt/d/nuoqi/Pure-Color/RGB-pipeline/.runtime-cache")
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_CACHE_ROOT))
os.environ.setdefault("TEMP", str(_CACHE_ROOT))
os.environ.setdefault("TMP", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_METRICS_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/step1 result l2norm/per_image_patch_metrics.json")
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-RGB-pipeline/step1 threshold l2norm")


def load_patch_metrics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    pure_values: List[float] = []
    mix_values: List[float] = []
    for arr in obj.get("pure", {}).values():
        pure_values.extend(arr)
    for arr in obj.get("mix", {}).values():
        mix_values.extend(arr)
    return (
        np.asarray(pure_values, dtype=np.float64),
        np.asarray(mix_values, dtype=np.float64),
    )


def candidate_thresholds(threshold_min: float, threshold_max: float, threshold_step: float) -> np.ndarray:
    if threshold_step <= 0:
        raise ValueError("threshold_step must be > 0")
    if threshold_max < threshold_min:
        raise ValueError("threshold_max must be >= threshold_min")
    count = int(np.floor((threshold_max - threshold_min) / threshold_step)) + 1
    values = threshold_min + np.arange(count, dtype=np.float64) * threshold_step
    if values.size == 0 or values[-1] < threshold_max - 1e-12:
        values = np.append(values, float(threshold_max))
    return values


def threshold_search_curve(
    pure_q: np.ndarray,
    mix_q: np.ndarray,
    threshold_min: float = 1.0,
    threshold_max: float = 1.5,
    threshold_step: float = 0.01,
) -> List[Dict[str, float]]:
    pure = np.asarray(pure_q, dtype=np.float64).reshape(-1)
    mix = np.asarray(mix_q, dtype=np.float64).reshape(-1)
    if pure.size == 0 or mix.size == 0:
        raise ValueError("pure_q and mix_q must both be non-empty")

    rows: List[Dict[str, float]] = []
    for threshold in candidate_thresholds(threshold_min, threshold_max, threshold_step):
        pure_keep_rate = float(np.mean(pure <= threshold))
        mix_keep_rate = float(np.mean(mix <= threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "pure_keep_rate": pure_keep_rate,
                "mix_keep_rate": mix_keep_rate,
                "score": pure_keep_rate - mix_keep_rate,
            }
        )
    return rows


def find_best_threshold(
    pure_q: np.ndarray,
    mix_q: np.ndarray,
    threshold_min: float = 1.0,
    threshold_max: float = 1.5,
    threshold_step: float = 0.01,
    min_pure_keep_rate: float = 0.6,
) -> Dict[str, float]:
    rows = threshold_search_curve(
        pure_q,
        mix_q,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        threshold_step=threshold_step,
    )
    if not rows:
        raise ValueError("No candidate thresholds generated")
    candidates = [row for row in rows if row["pure_keep_rate"] >= min_pure_keep_rate]
    if not candidates:
        raise ValueError(f"No candidate threshold satisfies pure_keep_rate >= {min_pure_keep_rate}")
    return max(candidates, key=lambda row: (row["score"], -row["mix_keep_rate"], -row["threshold"]))


def write_curve_csv(rows: Sequence[Dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "pure_keep_rate", "mix_keep_rate", "score"])
        writer.writeheader()
        writer.writerows(rows)


def plot_curve(rows: Sequence[Dict[str, float]], best: Dict[str, float], out_path: Path) -> None:
    thresholds = np.asarray([row["threshold"] for row in rows], dtype=np.float64)
    pure_keep = np.asarray([row["pure_keep_rate"] for row in rows], dtype=np.float64)
    mix_keep = np.asarray([row["mix_keep_rate"] for row in rows], dtype=np.float64)
    score = np.asarray([row["score"] for row in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=180)
    ax.plot(thresholds, pure_keep, label="pure_keep_rate", color="#4C78A8", linewidth=1.5)
    ax.plot(thresholds, mix_keep, label="mix_keep_rate", color="#E45756", linewidth=1.5)
    ax.plot(thresholds, score, label="score = pure_keep - mix_keep", color="#1F1F1F", linewidth=1.8)
    ax.axvline(best["threshold"], color="#2E8B57", linestyle="--", linewidth=1.2, label=f"best threshold = {best['threshold']:.6f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Rate / Score")
    ax.set_title("Step1 Threshold Search on All Training Patches")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def run_threshold_search(
    metrics_path: Path,
    output_dir: Path,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    min_pure_keep_rate: float,
) -> Path:
    pure_q, mix_q = load_patch_metrics(metrics_path)
    rows = threshold_search_curve(
        pure_q,
        mix_q,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        threshold_step=threshold_step,
    )
    best = find_best_threshold(
        pure_q,
        mix_q,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        threshold_step=threshold_step,
        min_pure_keep_rate=min_pure_keep_rate,
    )

    payload = {
        "metrics_path": str(metrics_path),
        "num_pure_patches": int(pure_q.size),
        "num_mix_patches": int(mix_q.size),
        "decision_rule": "predict pure patch when q_ratio <= threshold",
        "search_rule": "maximize pure_keep_rate - mix_keep_rate over all training patches",
        "min_pure_keep_rate": float(min_pure_keep_rate),
        "threshold_min": float(threshold_min),
        "threshold_max": float(threshold_max),
        "threshold_step": float(threshold_step),
        "best_threshold": best,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "threshold_search.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_curve_csv(rows, output_dir / "threshold_search_curve.csv")
    plot_curve(rows, best, output_dir / "threshold_search_plot.png")
    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search the best Step1 q-ratio threshold on all pure/mix training patches."
    )
    parser.add_argument("--metrics_path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threshold_min", type=float, default=1.0)
    parser.add_argument("--threshold_max", type=float, default=1.0055)
    parser.add_argument("--threshold_step", type=float, default=0.0001)
    parser.add_argument("--min_pure_keep_rate", type=float, default=0.6)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = run_threshold_search(
        args.metrics_path,
        args.output_dir,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        min_pure_keep_rate=args.min_pure_keep_rate,
    )
    print(f"Saved threshold search to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
