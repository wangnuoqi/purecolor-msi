"""Compare original Exp-B regions with independent 3x3/5x5 openings."""
import argparse
import colorsys
import csv
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from adaptive_debristle import adaptive_region_opening


def open_regions(region_ids, size, min_pixels=0):
    result = np.zeros_like(region_ids)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    for region in np.unique(region_ids[region_ids > 0]):
        mask = (region_ids == region).astype(np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        _, pieces, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
        keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_pixels)
        keep = keep[keep > 0]
        result[np.isin(pieces, keep)] = region
    return result


def adaptive_open_regions(region_ids, guide_rgb, min_pixels):
    result = np.zeros_like(region_ids)
    details = {'pruned_branches': 0, 'edge_protected_branches': 0}
    for region in np.unique(region_ids[region_ids > 0]):
        cleaned, stats = adaptive_region_opening(region_ids == region, guide_rgb)
        details['pruned_branches'] += stats['pruned_branches']
        details['edge_protected_branches'] += stats['edge_protected_branches']
        count, pieces, sizes, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=4)
        keep = np.flatnonzero(sizes[:, cv2.CC_STAT_AREA] >= min_pixels)
        keep = keep[keep > 0]
        result[np.isin(pieces, keep)] = region
    return result, details


def count_regions(region_ids):
    return sum(cv2.connectedComponents((region_ids == region).astype(np.uint8),
               connectivity=4)[0] - 1 for region in np.unique(region_ids[region_ids > 0]))


def region_overlay(base, ids, palette_ids):
    result = base.astype(np.float32).copy()
    for index, region in enumerate(palette_ids):
        color = np.array(colorsys.hsv_to_rgb((index * .61803398875 + .08) % 1, .88, 1)) * 255
        mask = ids == region
        result[mask] = .3 * result[mask] + .7 * color
    return np.rint(result).clip(0, 255).astype(np.uint8)


def png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()


def process_sample(args):
    sample, source, jpg_dir, output = args
    stem = Path(sample).stem
    with np.load(source / 'color_groups' / f'{stem}.npz') as data:
        components = data['component_ids'].copy()
    ids, counts = np.unique(components[components > 0], return_counts=True)
    selected = ids[counts >= int(np.ceil(.1 * components.size))]
    raw = np.where(np.isin(components, selected), components, 0)
    min_pixels = int(np.ceil(.1 * components.size))
    start = time.perf_counter()
    opening3 = open_regions(raw, 3, min_pixels=min_pixels)
    time3 = time.perf_counter() - start
    start = time.perf_counter()
    opening5 = open_regions(raw, 5, min_pixels=min_pixels)
    time5 = time.perf_counter() - start
    with Image.open(jpg_dir / f'{stem}.jpg') as image:
        jpg = np.asarray(image.convert('RGB')).copy()
    if jpg.shape[:2] != raw.shape:
        raise ValueError(f'JPG/mask shape mismatch: {stem}')
    start = time.perf_counter()
    adaptive, adaptive_details = adaptive_open_regions(raw, jpg, min_pixels)
    time_adaptive = time.perf_counter() - start
    width, height = raw.shape[1] * 6, raw.shape[0] * 6
    canvas = Image.new('RGB', (5 * width, height + 62), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    jpg_panel = cv2.resize(jpg, (width, height), interpolation=cv2.INTER_NEAREST)
    canvas.paste(Image.fromarray(jpg_panel), (0, 62))
    draw.text((10, 5), 'Input JPG', font=font, fill='black')
    masks = (raw, opening3, opening5, adaptive)
    titles = ('Original >=10%', 'Opening 3x3 + >=10%', 'Opening 5x5 + >=10%', 'Adaptive region pruning + >=10%')
    for index, (title, mask) in enumerate(zip(titles, masks), 1):
        panel = region_overlay(jpg, mask, selected)
        panel = cv2.resize(panel, (width, height), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(panel), (index * width, 62))
        remaining = count_regions(mask)
        draw.text((index * width + 10, 5), title, font=font, fill='black')
        draw.text((index * width + 10, 30), f'Regions: {remaining}/{len(selected)}; pixels: {np.count_nonzero(mask)}', font=font, fill='black')
    buffer = io.BytesIO()
    canvas.save(buffer, format='PNG')
    files = [(output / 'comparison' / f'{stem}.png', buffer.getvalue())]
    for name, mask in zip(('original', 'opening_3x3', 'opening_5x5', 'adaptive'), masks):
        files.append((output / f'{name}_region_ids' / f'{stem}.png', png_bytes(mask.astype(np.uint16))))
        files.append((output / f'{name}_masks' / f'{stem}.png', png_bytes((mask > 0).astype(np.uint8) * 255)))
    row = {'sample': sample, 'selected_regions': len(selected), 'original_pixels': int(np.count_nonzero(raw))}
    for size, mask, elapsed in ((3, opening3, time3), (5, opening5, time5)):
        row.update({f'opening_{size}_pixels': int(np.count_nonzero(mask)),
                    f'opening_{size}_removed_pixels': int(np.count_nonzero(raw) - np.count_nonzero(mask)),
                    f'opening_{size}_remaining_regions': count_regions(mask),
                    f'opening_{size}_ms': elapsed * 1000})
    row.update({'adaptive_pixels': int(np.count_nonzero(adaptive)),
                'adaptive_removed_pixels': int(np.count_nonzero(raw) - np.count_nonzero(adaptive)),
                'adaptive_remaining_regions': count_regions(adaptive),
                'adaptive_pruned_branches': adaptive_details['pruned_branches'],
                'adaptive_edge_protected_branches': adaptive_details['edge_protected_branches'],
                'adaptive_ms': time_adaptive * 1000})
    return row, files


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root / 'results/v3_norm_srgb_v2_full_10pct_final_colors')
    parser.add_argument('--output', type=Path, default=root / 'results/v3_norm_srgb_v2_region_adaptive_debristle')
    parser.add_argument('--workers', type=int, default=18)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be >=1')
    source, output = args.source.resolve(), args.output.resolve()
    summary = json.loads((source / 'summary.json').read_text())
    jpg_dir = Path(summary['input']).parent / 'jpg'
    with (source / 'per_image.csv').open() as file:
        samples = [r['sample'] for r in csv.DictReader(file)]
    for sample in samples:
        if not (jpg_dir / f'{Path(sample).stem}.jpg').is_file():
            raise FileNotFoundError(sample)
    output.mkdir(parents=True, exist_ok=args.overwrite)
    for folder in ('comparison', 'original_region_ids', 'opening_3x3_region_ids', 'opening_5x5_region_ids', 'adaptive_region_ids',
                   'original_masks', 'opening_3x3_masks', 'opening_5x5_masks', 'adaptive_masks'):
        (output / folder).mkdir(exist_ok=args.overwrite)
    cv2.setNumThreads(1)
    rows = []
    start = time.perf_counter()
    tasks = ((sample, source, jpg_dir, output) for sample in samples)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row, files in tqdm(executor.map(process_sample, tasks), total=len(samples), desc='Opening 3x3/5x5'):
            for path, contents in files:
                path.write_bytes(contents)
            rows.append(row)
    with (output / 'per_image.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {'source': str(source), 'checkpoint': summary['checkpoint'],
              'checkpoint_sha256': summary['checkpoint_sha256'], 'model_inference': 'cached predictions; no model rerun',
              'images': len(rows), 'workers': args.workers, 'panels': ['Input JPG', 'Original >=10%', 'Opening 3x3 + >=10%', 'Opening 5x5 + >=10%', 'Adaptive region pruning + >=10%'],
              'background': 'data/v3/jpg; no normalized-input display fallback',
              'operation': 'one elliptical-kernel opening per original selected region, independently from original for both sizes',
              'area_selection': 'all original 4-connected regions with area >=10% of image',
              'fallback': False, 'post_opening_area_filter': True,
              'post_opening_area_rule': 'split each opened original region into 4-connected pieces; drop each piece smaller than 10% of full image pixels',
              'adaptive_method': 'trace skeleton terminal branches, prune narrow branches relative to region median thickness, preserve branches with strong JPG edge support, then drop resulting 4-connected pieces smaller than 10%',
              'selected_regions': sum(r['selected_regions'] for r in rows),
              'runtime_seconds': time.perf_counter() - start}
    for size in (3, 5):
        result[f'opening_{size}_changed_images'] = sum(r[f'opening_{size}_removed_pixels'] > 0 for r in rows)
        result[f'opening_{size}_removed_pixels'] = sum(r[f'opening_{size}_removed_pixels'] for r in rows)
    result['adaptive_pruned_branches'] = sum(r['adaptive_pruned_branches'] for r in rows)
    result['adaptive_edge_protected_branches'] = sum(r['adaptive_edge_protected_branches'] for r in rows)
    result['adaptive_removed_pixels'] = sum(r['adaptive_removed_pixels'] for r in rows)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
