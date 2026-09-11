#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

ROOT = Path('/mnt/d/nuoqi/Pure-Color')
RGB_VIS_DIR = ROOT / 'RGB-pipeline'
MSI_VIS_DIR = ROOT / 'RGB-MSI-Feature' / 'combo_stage_pipeline'

if str(RGB_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(RGB_VIS_DIR))
if str(MSI_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(MSI_VIS_DIR))

import visualize_step1_step2_cases as rgb_vis  # noqa: E402
import visualize_stage2_size3_p1 as msi_vis  # noqa: E402
from combo_pipeline_core import Stage1Config  # noqa: E402
from combo_stage_pipeline import load_combo_specs_from_selection_json  # noqa: E402

DEFAULT_AGREEMENT_CSV = ROOT / '3_9_combined' / 'rgb_msi_agreement_lists' / 'rgb_msi_agreement_all.csv'
DEFAULT_OUTPUT_DIR = ROOT / '3_9_combined' / 'vis_p80_size3_area'

DEFAULT_RGB_THRESHOLD_JSON = ROOT / '3_9_combined' / 'RGB' / 'step1_threshold_search_from_msi_train_csv_win64_stride32' / 'threshold_search.json'
DEFAULT_RGB_STEP2_JSON = ROOT / '3_9_combined' / 'RGB' / 'step2_rgbcoord_accuracy_search_from_msi_train_csv_win64_stride32' / 'step2_rgbcoord_accuracy_search.json'
DEFAULT_RGB_PURE_DIR = ROOT / 'RGB-pipeline' / 'data' / 'purecolor_new_blf'
DEFAULT_RGB_MIX_DIR = ROOT / 'RGB-pipeline' / 'data' / 'mixcolor_new_blf'
DEFAULT_RGB_DOWNSAMPLE_DIR = ROOT / 'RGB-pipeline' / 'data' / 'downsample_x8'
DEFAULT_RGB_JPG_DIR = ROOT / 'RGB-pipeline' / 'data' / 'JPG'

DEFAULT_MSI_SELECTION_JSON = ROOT / 'RGB-MSI-Feature' / 'try2-l2norm-thsearch' / 'min_mix_gap_selection_results' / 'min_mix_gap_selection.json'
DEFAULT_MSI_BEST_EPS_JSON = ROOT / 'RGB-MSI-Feature' / 'combo_stage_pipeline' / 'search_records' / 'p80_size3_area_stage2_search_summary.json'
DEFAULT_MSI_PURE_DIR = ROOT / 'RGB-MSI-Feature' / 'MSI-raw' / 'Data' / 'pure color-blf'
DEFAULT_MSI_MIX_DIR = ROOT / 'RGB-MSI-Feature' / 'MSI-raw' / 'Data' / 'mix color-blf'
DEFAULT_MSI_JPG_DIR = ROOT / 'RGB-MSI-Feature' / 'MSI-raw' / 'Data' / 'jpg'

CATEGORY_ORDER = [
    'both_correct',
    'rgb_correct_msi_wrong',
    'rgb_wrong_msi_correct',
    'both_wrong',
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Generate paired 3ch RGB and 9ch MSI visualizations grouped by RGB/MSI agreement category.'
    )
    parser.add_argument('--agreement_csv', type=Path, default=DEFAULT_AGREEMENT_CSV)
    parser.add_argument('--output_dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--category', action='append', choices=CATEGORY_ORDER, help='Render only this category. Can be passed multiple times.')
    parser.add_argument('--limit', type=int, default=0, help='Max cases per category; 0 means all.')
    parser.add_argument('--skip_existing', action='store_true')

    parser.add_argument('--rgb_threshold_json', type=Path, default=DEFAULT_RGB_THRESHOLD_JSON)
    parser.add_argument('--rgb_step2_json', type=Path, default=DEFAULT_RGB_STEP2_JSON)
    parser.add_argument('--rgb_pure_dir', type=Path, default=DEFAULT_RGB_PURE_DIR)
    parser.add_argument('--rgb_mix_dir', type=Path, default=DEFAULT_RGB_MIX_DIR)
    parser.add_argument('--rgb_downsample_dir', type=Path, default=DEFAULT_RGB_DOWNSAMPLE_DIR)
    parser.add_argument('--rgb_jpg_dir', type=Path, default=DEFAULT_RGB_JPG_DIR)

    parser.add_argument('--msi_selection_json', type=Path, default=DEFAULT_MSI_SELECTION_JSON)
    parser.add_argument('--msi_best_eps_json', type=Path, default=DEFAULT_MSI_BEST_EPS_JSON)
    parser.add_argument('--msi_pure_dir', type=Path, default=DEFAULT_MSI_PURE_DIR)
    parser.add_argument('--msi_mix_dir', type=Path, default=DEFAULT_MSI_MIX_DIR)
    parser.add_argument('--msi_jpg_dir', type=Path, default=DEFAULT_MSI_JPG_DIR)

    parser.add_argument('--percentile', type=float, default=80.0)
    parser.add_argument('--group_size', type=int, default=3)
    parser.add_argument('--rgb_win_h', type=int, default=64)
    parser.add_argument('--rgb_win_w', type=int, default=64)
    parser.add_argument('--rgb_stride_h', type=int, default=32)
    parser.add_argument('--rgb_stride_w', type=int, default=32)
    parser.add_argument('--msi_win_h', type=int, default=48)
    parser.add_argument('--msi_win_w', type=int, default=48)
    parser.add_argument('--msi_stride_h', type=int, default=24)
    parser.add_argument('--msi_stride_w', type=int, default=24)
    parser.add_argument('--coord_mode', choices=('sum_ratio', 'l2_sum_ratio', 'l2_mean'), default='sum_ratio')
    parser.add_argument('--image_pure_area_threshold', type=float, default=0.60)
    return parser


def load_rows(path: Path, categories: set[str] | None, limit: int) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = {cat: [] for cat in CATEGORY_ORDER}
    with path.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            category = row['category']
            if categories is not None and category not in categories:
                continue
            if category not in grouped:
                grouped[category] = []
            if limit > 0 and len(grouped[category]) >= limit:
                continue
            grouped[category].append(row)
    return grouped


def render_rgb(row: Dict[str, str], args, out_path: Path, rank_aligned_jpg_map, metric_threshold: float, dbscan_eps: float, dbscan_min_samples: int) -> None:
    image_path = Path(row['rgb_file_path'])
    case = rgb_vis.evaluate_case(
        image_path=image_path,
        jpg_dir=args.rgb_jpg_dir,
        rank_aligned_jpg_map=rank_aligned_jpg_map,
        metric_threshold=metric_threshold,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        image_pure_area_threshold=args.image_pure_area_threshold,
        win_h=args.rgb_win_h,
        win_w=args.rgb_win_w,
        stride_h=args.rgb_stride_h,
        stride_w=args.rgb_stride_w,
    )
    case['gt_label'] = row['gt_label']
    rgb_vis.draw_case_panel(case, out_path, scatter_xlim=(0.0, 1.0), scatter_ylim=(0.0, 1.0))


def render_msi(row: Dict[str, str], args, out_path: Path, combo_specs, best_param_map, stage1_config: Stage1Config) -> None:
    image_path = Path(row['msi_file_path'])
    cube = __import__('numpy').load(image_path)
    disp_img = msi_vis._display_image_for_cube(image_path, cube, args.msi_jpg_dir)
    msi_vis._render_2x3(
        image_path=image_path,
        cube=cube,
        disp_img=disp_img,
        combo_specs=combo_specs,
        best_param_map=best_param_map,
        stage1_config=stage1_config,
        image_pure_area_threshold=args.image_pure_area_threshold,
        coord_mode=args.coord_mode,
        out_path=out_path,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    selected_categories = set(args.category) if args.category else None
    grouped = load_rows(args.agreement_csv, selected_categories, args.limit)

    rgb_metric_threshold = rgb_vis.load_metric_threshold(args.rgb_threshold_json)
    rgb_dbscan_eps, rgb_dbscan_min_samples = rgb_vis.load_step2_params(args.rgb_step2_json)
    rgb_rank_aligned_jpg_map = rgb_vis.build_rank_aligned_jpg_map(
        [p for p in args.rgb_downsample_dir.iterdir() if p.is_file() and p.suffix.lower() == '.png'],
        [p for p in args.rgb_jpg_dir.iterdir() if p.is_file() and p.suffix.lower() == '.jpg'],
    )

    combo_specs = load_combo_specs_from_selection_json(
        selection_json=args.msi_selection_json,
        percentile=args.percentile,
        group_size=args.group_size,
    )
    best_param_map = msi_vis._load_best_param_map(args.msi_best_eps_json, fallback_min_samples=None)
    stage1_config = Stage1Config(
        win_h=args.msi_win_h,
        win_w=args.msi_win_w,
        stride_h=args.msi_stride_h,
        stride_w=args.msi_stride_w,
    )

    summary = []
    for category in CATEGORY_ORDER:
        rows = grouped.get(category, [])
        if not rows:
            continue
        category_dir = args.output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        rendered = 0
        skipped = 0
        for idx, row in enumerate(rows, start=1):
            join_key = row['join_key']
            gt = row['gt_label']
            rgb_pred = row['rgb_pred_label']
            msi_pred = row['msi_pred_label']
            prefix = f'{join_key}__gt-{gt}__rgb-{rgb_pred}__msi-{msi_pred}'
            rgb_out = category_dir / f'{prefix}__3ch.png'
            msi_out = category_dir / f'{prefix}__9ch.png'
            if args.skip_existing and rgb_out.exists() and msi_out.exists():
                skipped += 1
                continue
            print(f'[{category}] {idx}/{len(rows)} {join_key}', flush=True)
            if not (args.skip_existing and rgb_out.exists()):
                render_rgb(row, args, rgb_out, rgb_rank_aligned_jpg_map, rgb_metric_threshold, rgb_dbscan_eps, rgb_dbscan_min_samples)
            if not (args.skip_existing and msi_out.exists()):
                render_msi(row, args, msi_out, combo_specs, best_param_map, stage1_config)
            rendered += 1
        summary.append({'category': category, 'requested': len(rows), 'rendered': rendered, 'skipped': skipped})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'render_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
