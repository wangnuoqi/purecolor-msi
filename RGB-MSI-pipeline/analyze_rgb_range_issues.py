#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np


DEFAULT_INPUT_DIRS = [
    Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/Data/mix color-rgb"),
    Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/Data/pure color-rgb"),
]
DEFAULT_OUTPUT_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/vis")
DEFAULT_TXT = DEFAULT_OUTPUT_DIR / "rgb_range_issue_report.txt"
DEFAULT_JSON = DEFAULT_OUTPUT_DIR / "rgb_range_issue_report.json"
CHANNEL_NAMES = ["R", "G", "B"]


@dataclass
class ImageStats:
    source: str
    file_name: str
    file_path: str
    shape: List[int]
    dtype: str
    global_min: int
    global_max: int
    global_mean: float
    per_channel_min: List[int]
    per_channel_max: List[int]
    per_channel_mean: List[float]
    per_channel_p01: List[float]
    per_channel_p50: List[float]
    per_channel_p99: List[float]
    dark_pixel_ratio: float
    bright_pixel_ratio: float
    is_all_dark: bool
    is_all_bright: bool
    is_uint16: bool
    is_shape_hwc3: bool


def _collect_npy_files(input_dirs: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for input_dir in input_dirs:
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        files.extend(sorted(p for p in input_dir.rglob("*.npy") if p.is_file()))
    if not files:
        raise RuntimeError("No .npy files found in the specified input directories.")
    return files


def _to_int_list(values: Iterable[np.integer | int]) -> List[int]:
    return [int(v) for v in values]


def _to_float_list(values: Iterable[np.floating | float]) -> List[float]:
    return [float(v) for v in values]


def analyze_one_file(array_path: Path, dark_upper: int, bright_lower: int) -> ImageStats:
    cube = np.load(array_path)
    if cube.ndim == 3:
        per_channel_min = _to_int_list(np.min(cube, axis=(0, 1)))
        per_channel_max = _to_int_list(np.max(cube, axis=(0, 1)))
        per_channel_mean = _to_float_list(np.mean(cube, axis=(0, 1), dtype=np.float64))
        per_channel_p01 = _to_float_list(np.percentile(cube, 1, axis=(0, 1)))
        per_channel_p50 = _to_float_list(np.percentile(cube, 50, axis=(0, 1)))
        per_channel_p99 = _to_float_list(np.percentile(cube, 99, axis=(0, 1)))
    else:
        per_channel_min = []
        per_channel_max = []
        per_channel_mean = []
        per_channel_p01 = []
        per_channel_p50 = []
        per_channel_p99 = []

    global_min = int(np.min(cube))
    global_max = int(np.max(cube))
    global_mean = float(np.mean(cube, dtype=np.float64))
    dark_pixel_ratio = float(np.mean(cube <= dark_upper))
    bright_pixel_ratio = float(np.mean(cube >= bright_lower))
    is_all_dark = bool(global_max <= dark_upper)
    is_all_bright = bool(global_min >= bright_lower)

    return ImageStats(
        source=array_path.parent.name,
        file_name=array_path.name,
        file_path=str(array_path),
        shape=list(cube.shape),
        dtype=str(cube.dtype),
        global_min=global_min,
        global_max=global_max,
        global_mean=global_mean,
        per_channel_min=per_channel_min,
        per_channel_max=per_channel_max,
        per_channel_mean=per_channel_mean,
        per_channel_p01=per_channel_p01,
        per_channel_p50=per_channel_p50,
        per_channel_p99=per_channel_p99,
        dark_pixel_ratio=dark_pixel_ratio,
        bright_pixel_ratio=bright_pixel_ratio,
        is_all_dark=is_all_dark,
        is_all_bright=is_all_bright,
        is_uint16=bool(cube.dtype == np.uint16),
        is_shape_hwc3=bool(cube.ndim == 3 and cube.shape[-1] == 3),
    )


def _build_report_lines(
    stats_list: Sequence[ImageStats],
    dark_upper: int,
    bright_lower: int,
) -> List[str]:
    total = len(stats_list)
    dark_issues = [item for item in stats_list if item.is_all_dark]
    bright_issues = [item for item in stats_list if item.is_all_bright]
    bad_dtype = [item for item in stats_list if not item.is_uint16]
    bad_shape = [item for item in stats_list if not item.is_shape_hwc3]

    global_mins = np.asarray([item.global_min for item in stats_list], dtype=np.int64)
    global_maxs = np.asarray([item.global_max for item in stats_list], dtype=np.int64)
    global_means = np.asarray([item.global_mean for item in stats_list], dtype=np.float64)
    dark_ratios = np.asarray([item.dark_pixel_ratio for item in stats_list], dtype=np.float64)
    bright_ratios = np.asarray([item.bright_pixel_ratio for item in stats_list], dtype=np.float64)

    lines: List[str] = []
    lines.append("RGB range issue report")
    lines.append("")
    lines.append(f"Total npy files: {total}")
    lines.append(f"Dark rule: whole image global_max <= {dark_upper}")
    lines.append(f"Bright rule: whole image global_min >= {bright_lower}")
    lines.append("")
    lines.append(f"Files with non-uint16 dtype: {len(bad_dtype)}")
    lines.append(f"Files with shape not [H, W, 3]: {len(bad_shape)}")
    lines.append(f"All-dark files: {len(dark_issues)}")
    lines.append(f"All-bright files: {len(bright_issues)}")
    lines.append("")
    lines.append("Dataset-level value summary")
    lines.append(
        f"global_min across files: min={int(global_mins.min())}, median={float(np.median(global_mins)):.2f}, max={int(global_mins.max())}"
    )
    lines.append(
        f"global_max across files: min={int(global_maxs.min())}, median={float(np.median(global_maxs)):.2f}, max={int(global_maxs.max())}"
    )
    lines.append(
        f"global_mean across files: min={float(global_means.min()):.2f}, median={float(np.median(global_means)):.2f}, max={float(global_means.max()):.2f}"
    )
    lines.append(
        f"dark_pixel_ratio across files: min={float(dark_ratios.min()):.4f}, median={float(np.median(dark_ratios)):.4f}, max={float(dark_ratios.max()):.4f}"
    )
    lines.append(
        f"bright_pixel_ratio across files: min={float(bright_ratios.min()):.4f}, median={float(np.median(bright_ratios)):.4f}, max={float(bright_ratios.max()):.4f}"
    )
    lines.append("")
    lines.append("Per-channel summary across files")
    for idx, channel_name in enumerate(CHANNEL_NAMES):
        mins = np.asarray([item.per_channel_min[idx] for item in stats_list], dtype=np.int64)
        maxs = np.asarray([item.per_channel_max[idx] for item in stats_list], dtype=np.int64)
        means = np.asarray([item.per_channel_mean[idx] for item in stats_list], dtype=np.float64)
        p01s = np.asarray([item.per_channel_p01[idx] for item in stats_list], dtype=np.float64)
        p50s = np.asarray([item.per_channel_p50[idx] for item in stats_list], dtype=np.float64)
        p99s = np.asarray([item.per_channel_p99[idx] for item in stats_list], dtype=np.float64)
        lines.append(
            f"{channel_name} min across files: min={int(mins.min())}, median={float(np.median(mins)):.2f}, max={int(mins.max())}"
        )
        lines.append(
            f"{channel_name} max across files: min={int(maxs.min())}, median={float(np.median(maxs)):.2f}, max={int(maxs.max())}"
        )
        lines.append(
            f"{channel_name} mean across files: min={float(means.min()):.2f}, median={float(np.median(means)):.2f}, max={float(means.max()):.2f}"
        )
        lines.append(
            f"{channel_name} p01 across files: min={float(p01s.min()):.2f}, median={float(np.median(p01s)):.2f}, max={float(p01s.max()):.2f}"
        )
        lines.append(
            f"{channel_name} p50 across files: min={float(p50s.min()):.2f}, median={float(np.median(p50s)):.2f}, max={float(p50s.max()):.2f}"
        )
        lines.append(
            f"{channel_name} p99 across files: min={float(p99s.min()):.2f}, median={float(np.median(p99s)):.2f}, max={float(p99s.max()):.2f}"
        )
    lines.append("")
    lines.append("All-dark files")
    if dark_issues:
        for item in dark_issues:
            lines.append(
                f"{item.file_name}\tsource={item.source}\tmin={item.global_min}\tmax={item.global_max}\tmean={item.global_mean:.2f}"
            )
    else:
        lines.append("(none)")
    lines.append("")
    lines.append("All-bright files")
    if bright_issues:
        for item in bright_issues:
            lines.append(
                f"{item.file_name}\tsource={item.source}\tmin={item.global_min}\tmax={item.global_max}\tmean={item.global_mean:.2f}"
            )
    else:
        lines.append("(none)")
    lines.append("")
    lines.append("Files with non-uint16 dtype")
    if bad_dtype:
        for item in bad_dtype:
            lines.append(f"{item.file_name}\tsource={item.source}\tdtype={item.dtype}\tshape={item.shape}")
    else:
        lines.append("(none)")
    lines.append("")
    lines.append("Files with shape not [H, W, 3]")
    if bad_shape:
        for item in bad_shape:
            lines.append(f"{item.file_name}\tsource={item.source}\tdtype={item.dtype}\tshape={item.shape}")
    else:
        lines.append("(none)")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze RGB npy files for all-dark / all-bright range issues and channel distributions."
    )
    parser.add_argument("--input", type=Path, nargs="+", default=DEFAULT_INPUT_DIRS, help="Input directories to scan recursively.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for output reports.")
    parser.add_argument("--dark_upper", type=int, default=50, help="Image is all-dark if global_max <= dark_upper.")
    parser.add_argument("--bright_lower", type=int, default=16333, help="Image is all-bright if global_min >= bright_lower.")
    args = parser.parse_args()

    files = _collect_npy_files(args.input)
    stats_list = [analyze_one_file(path, dark_upper=args.dark_upper, bright_lower=args.bright_lower) for path in files]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = args.output_dir / DEFAULT_TXT.name
    json_path = args.output_dir / DEFAULT_JSON.name

    report_lines = _build_report_lines(stats_list, dark_upper=args.dark_upper, bright_lower=args.bright_lower)
    txt_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    payload: Dict[str, object] = {
        "summary": {
            "total_files": len(stats_list),
            "dark_rule": f"global_max <= {args.dark_upper}",
            "bright_rule": f"global_min >= {args.bright_lower}",
            "all_dark_count": int(sum(item.is_all_dark for item in stats_list)),
            "all_bright_count": int(sum(item.is_all_bright for item in stats_list)),
            "non_uint16_count": int(sum(not item.is_uint16 for item in stats_list)),
            "bad_shape_count": int(sum(not item.is_shape_hwc3 for item in stats_list)),
        },
        "images": [asdict(item) for item in stats_list],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved text report to: {txt_path}")
    print(f"Saved json report to: {json_path}")
    print(f"Total files: {len(stats_list)}")
    print(f"All-dark files: {sum(item.is_all_dark for item in stats_list)}")
    print(f"All-bright files: {sum(item.is_all_bright for item in stats_list)}")


if __name__ == "__main__":
    main()
