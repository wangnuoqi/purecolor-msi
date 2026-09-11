from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Dict, Iterable

import numpy as np


EPS = 1e-8
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDRESULT_DIR = PROJECT_ROOT / "predresult"
DEFAULT_VIS_ROOT = PROJECT_ROOT / "vis"
DEFAULT_GT_DIR = Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/purecolor_20260624_rgbwp/numpy_labels")
DEFAULT_REPORT_PATH = DEFAULT_VIS_ROOT / "overlap_report.md"
DEFAULT_OUTPUT_ROOT = DEFAULT_VIS_ROOT / "overlap_subsets"


def angular_error_deg(pred_white_point: np.ndarray, gt_white_point: np.ndarray) -> float:
    pred = np.asarray(pred_white_point, dtype=np.float64)
    gt = np.asarray(gt_white_point, dtype=np.float64)
    pred_norm = pred / max(float(np.linalg.norm(pred)), EPS)
    gt_norm = gt / max(float(np.linalg.norm(gt)), EPS)
    dot = float(np.clip(np.dot(pred_norm, gt_norm), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def _load_txt_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [row["sample_name"] for row in csv.DictReader(handle, delimiter="\t")]


def _load_error_table(predresult_dir: Path, gt_dir: Path) -> dict[str, dict[str, float]]:
    pcc_dir = predresult_dir / "PCC"
    pcanet_dir = predresult_dir / "pcanet"
    table: dict[str, dict[str, float]] = {}
    for pcanet_path in sorted(pcanet_dir.glob("*.npy")):
        stem = pcanet_path.stem
        pcc_path = pcc_dir / f"{stem}.npy"
        gt_path = gt_dir / f"{stem}.npy"
        if not pcc_path.is_file() or not gt_path.is_file():
            continue
        pcanet_pred = np.load(pcanet_path).astype(np.float32)
        pcc_pred = np.load(pcc_path).astype(np.float32)
        gt = np.load(gt_path).astype(np.float32)
        pcanet_err = angular_error_deg(pcanet_pred, gt)
        pcc_err = angular_error_deg(pcc_pred, gt)
        table[stem] = {
            "pcanet_err": pcanet_err,
            "pcc_err": pcc_err,
            "delta_pcc_minus_pcanet": pcc_err - pcanet_err,
        }
    return table


def _copy_samples(sample_ids: Iterable[str], source_dir: Path, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for sample_id in sorted(sample_ids):
        source = source_dir / f"{sample_id}__comparison.png"
        if not source.is_file():
            continue
        shutil.copy2(source, target_dir / source.name)
        copied += 1
    return copied


def _format_stats(name: str, sample_ids: set[str], table: dict[str, dict[str, float]]) -> str:
    rows = [(sid, table[sid]) for sid in sorted(sample_ids) if sid in table]
    if not rows:
        return f"### {name}\n\nCount: 0\n"
    pcanet_mean = sum(item["pcanet_err"] for _, item in rows) / len(rows)
    pcc_mean = sum(item["pcc_err"] for _, item in rows) / len(rows)
    lines = [f"### {name}", "", f"Count: {len(rows)}", f"- PCNet mean error: {pcanet_mean:.4f}", f"- PCC mean error: {pcc_mean:.4f}", ""]
    lines.append("| sample | PCNet err | PCC err | PCC-PCNet |")
    lines.append("| --- | ---: | ---: | ---: |")
    for sid, item in rows:
        lines.append(
            f"| {sid} | {item['pcanet_err']:.4f} | {item['pcc_err']:.4f} | {item['delta_pcc_minus_pcanet']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_report_and_copy(
    predresult_dir: Path,
    vis_root: Path,
    gt_dir: Path,
    report_path: Path,
    output_root: Path,
) -> Path:
    pcc_worst = set(_load_txt_ids(predresult_dir / "pcc_worst25.txt"))
    pcanet_worst = set(_load_txt_ids(predresult_dir / "pcanet_worst25.txt"))
    pcc_best = set(_load_txt_ids(predresult_dir / "pcc_best25.txt"))
    pcanet_best = set(_load_txt_ids(predresult_dir / "pcanet_best25.txt"))
    table = _load_error_table(predresult_dir, gt_dir)

    sections = {
        "worst_overlap": pcc_worst & pcanet_worst,
        "pcc_only_worst": pcc_worst - pcanet_worst,
        "pcanet_only_worst": pcanet_worst - pcc_worst,
        "best_overlap": pcc_best & pcanet_best,
        "pcc_only_best": pcc_best - pcanet_best,
        "pcanet_only_best": pcanet_best - pcc_best,
    }

    source_dirs: Dict[str, Path] = {
        "worst_overlap": vis_root / "vis_pccworst25",
        "pcc_only_worst": vis_root / "vis_pccworst25",
        "pcanet_only_worst": vis_root / "vis_pcanetworst25",
        "best_overlap": vis_root / "vis_pccbest25",
        "pcc_only_best": vis_root / "vis_pccbest25",
        "pcanet_only_best": vis_root / "vis_pcanetbest25",
    }
    for name, sample_ids in sections.items():
        _copy_samples(sample_ids, source_dirs[name], output_root / name)

    report_lines = [
        "# PCNet vs PCC Overlap Report",
        "",
        "## Worst25 Overlap",
        f"- PCC worst25 count: {len(pcc_worst)}",
        f"- PCNet worst25 count: {len(pcanet_worst)}",
        f"- Overlap count: {len(sections['worst_overlap'])}",
        f"- Overlap ratio vs each 25% set: {len(sections['worst_overlap']) / len(pcc_worst):.4f}" if pcc_worst else "- Overlap ratio vs each 25% set: 0.0000",
        "",
        "## Best25 Overlap",
        f"- PCC best25 count: {len(pcc_best)}",
        f"- PCNet best25 count: {len(pcanet_best)}",
        f"- Overlap count: {len(sections['best_overlap'])}",
        f"- Overlap ratio vs each 25% set: {len(sections['best_overlap']) / len(pcc_best):.4f}" if pcc_best else "- Overlap ratio vs each 25% set: 0.0000",
        "",
        _format_stats("Worst Overlap", sections["worst_overlap"], table),
        _format_stats("PCC Only Worst", sections["pcc_only_worst"], table),
        _format_stats("PCNet Only Worst", sections["pcanet_only_worst"], table),
        _format_stats("Best Overlap", sections["best_overlap"], table),
        _format_stats("PCC Only Best", sections["pcc_only_best"], table),
        _format_stats("PCNet Only Best", sections["pcanet_only_best"], table),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate overlap report and copied visualization subsets for PCC/PCNet best/worst quartiles.")
    parser.add_argument("--predresult-dir", type=Path, default=DEFAULT_PREDRESULT_DIR, help="Directory containing best/worst txts and prediction npys")
    parser.add_argument("--vis-root", type=Path, default=DEFAULT_VIS_ROOT, help="Root vis directory containing existing visualization folders")
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR, help="Directory containing GT white-point npy files")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH, help="Output markdown report path")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output directory for copied subsets")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report_path = generate_report_and_copy(
        predresult_dir=args.predresult_dir,
        vis_root=args.vis_root,
        gt_dir=args.gt_dir,
        report_path=args.report_path,
        output_root=args.output_root,
    )
    print(f"Saved overlap report to: {report_path}")
    print(f"Copied subset folders under: {args.output_root}")


if __name__ == "__main__":
    main()
