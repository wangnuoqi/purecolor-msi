from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List

import numpy as np


EPS = 1e-8
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PCANET_DIR = PROJECT_ROOT / "predresult" / "pcanet"
DEFAULT_PCC_DIR = PROJECT_ROOT / "predresult" / "PCC"
DEFAULT_GT_DIR = Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/purecolor_20260624_rgbwp/numpy_labels")
DEFAULT_OUTPUT_TXT = PROJECT_ROOT / "predresult" / "pcanet_worst25.txt"


def angular_error_deg(pred_white_point: np.ndarray, gt_white_point: np.ndarray) -> float:
    pred = np.asarray(pred_white_point, dtype=np.float64)
    gt = np.asarray(gt_white_point, dtype=np.float64)
    if pred.shape != (3,) or gt.shape != (3,):
        raise ValueError(f"Expected white point shape (3,), got {pred.shape} and {gt.shape}")
    pred_norm = pred / max(float(np.linalg.norm(pred)), EPS)
    gt_norm = gt / max(float(np.linalg.norm(gt)), EPS)
    dot = float(np.clip(np.dot(pred_norm, gt_norm), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def _format_white_point(values: np.ndarray) -> str:
    return ",".join(f"{float(value):.8f}" for value in np.asarray(values, dtype=np.float32).tolist())


def export_worst25_txt(
    pcanet_dir: Path,
    pcc_dir: Path,
    gt_dir: Path,
    output_txt: Path,
) -> Path:
    pcanet_paths = sorted(pcanet_dir.glob("*.npy"))
    if not pcanet_paths:
        raise RuntimeError(f"No PCNet prediction files found under {pcanet_dir}")

    rows: List[tuple[float, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for pcanet_path in pcanet_paths:
        sample_name = pcanet_path.stem
        pcc_path = pcc_dir / f"{sample_name}.npy"
        gt_path = gt_dir / f"{sample_name}.npy"
        if not pcc_path.is_file():
            raise FileNotFoundError(f"Missing PCC prediction file: {pcc_path}")
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing GT white point file: {gt_path}")

        pcanet_pred = np.load(pcanet_path).astype(np.float32)
        pcc_pred = np.load(pcc_path).astype(np.float32)
        gt_white_point = np.load(gt_path).astype(np.float32)
        error_deg = angular_error_deg(pcanet_pred, gt_white_point)
        rows.append((error_deg, sample_name, pcanet_pred, pcc_pred, gt_white_point))

    rows.sort(key=lambda item: item[0])
    worst_count = max(1, math.ceil(len(rows) * 0.25))
    worst_rows = list(reversed(rows[-worst_count:]))

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    lines = ["sample_name\tpcanet_angular_error_deg\tpcnet_pred_white_point\tpcc_pred_white_point\tgt_white_point"]
    for error_deg, sample_name, pcanet_pred, pcc_pred, gt_white_point in worst_rows:
        lines.append(
            "\t".join(
                [
                    sample_name,
                    f"{error_deg:.8f}",
                    _format_white_point(pcanet_pred),
                    _format_white_point(pcc_pred),
                    _format_white_point(gt_white_point),
                ]
            )
        )

    output_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_txt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find PCNet worst-25% samples using existing prediction files and GT white points."
    )
    parser.add_argument("--pcanet-dir", type=Path, default=DEFAULT_PCANET_DIR, help="Directory with PCNet .npy predictions")
    parser.add_argument("--pcc-dir", type=Path, default=DEFAULT_PCC_DIR, help="Directory with PCC .npy predictions")
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR, help="Directory with GT white-point .npy files")
    parser.add_argument("--output-txt", type=Path, default=DEFAULT_OUTPUT_TXT, help="Output txt path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_txt = export_worst25_txt(
        pcanet_dir=args.pcanet_dir,
        pcc_dir=args.pcc_dir,
        gt_dir=args.gt_dir,
        output_txt=args.output_txt,
    )
    print(f"Saved PCNet worst-25% samples to: {output_txt}")


if __name__ == "__main__":
    main()
