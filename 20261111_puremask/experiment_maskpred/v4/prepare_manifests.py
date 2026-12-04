"""Build V4 CSVs without changing source splits or source manifests."""
import csv
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / 'data'
SOURCES = {
    'v1': DATA / 'v1/generated_linearraw/train_val_test_split_linear.csv',
    'v1_add': DATA / 'v1_add/generated_exp_b/train_val_test_split_linear.csv',
    'validation': DATA / 'v2/syndata/inputs_500/manifest.csv',
}
ADDV2 = DATA / 'v1_addv2/generated'
ADDV3 = DATA / 'v1_addv3/generated'


def _norm_srgb(image):
    """Per-image min-max normalize linear RGB, then apply the sRGB transfer curve."""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError('Expected a finite RGB image')
    low, high = float(x.min()), float(x.max())
    x = (x - low) / (high - low) if high > low else np.zeros_like(x)
    encoded = np.where(x <= 0.0031308, 12.92 * x,
                       1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.rint(encoded.clip(0, 1) * 255).astype(np.uint8)


def _prepare_generated(output, root, name, check_files=True):
    source = root / 'manifest.csv'
    if not source.is_file():
        raise FileNotFoundError(f'Missing generated {name} manifest: {source}')
    with source.open(newline='', encoding='utf-8-sig') as f:
        original = list(csv.DictReader(f))
    if not original:
        raise ValueError(f'Empty source: {source}')
    image_dir = root / 'images_norm_srgb'
    image_dir.mkdir(exist_ok=True)
    rows = []
    for row in original:
        image_linear = root / row['image_linear']
        image_norm = image_dir / image_linear.name
        mask = root / row['mask']
        instance_ids = root / 'instance_ids' / image_linear.name
        if check_files and (not image_linear.is_file() or not mask.is_file() or not instance_ids.is_file()):
            raise FileNotFoundError(f'Missing input, mask, or instance IDs: {image_linear}, {mask}, {instance_ids}')
        if not image_norm.is_file():
            with Image.open(image_linear) as image:
                Image.fromarray(_norm_srgb(np.asarray(image.convert('RGB')))).save(image_norm)
        rows.append({'sample': row['sample'], 'split': 'train',
                     'image_norm_srgb': os.path.relpath(image_norm, output),
                     'mask': os.path.relpath(mask, output),
                     'instance_ids': os.path.relpath(instance_ids, output)})
    target = output / f'{name}_norm_srgb.csv'
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    if target.exists() and target.read_bytes() == temporary.read_bytes():
        temporary.unlink()
    else:
        temporary.replace(target)
    print(f'{name}: {len(rows)} rows -> {target}')


def _prepare_addv2(output, check_files=True):
    _prepare_generated(output, ADDV2, 'v1_addv2', check_files=check_files)


def _prepare_addv3(output, check_files=True):
    _prepare_generated(output, ADDV3, 'v1_addv3', check_files=check_files)


def prepare(check_files=True, variant='grayworld_gamma', addv2=False, addv3=False):
    if variant not in ('grayworld_gamma', 'norm_srgb'):
        raise ValueError(f'Unsupported input variant: {variant}')
    output = BASE / 'manifests'
    output.mkdir(exist_ok=True)
    image_column = f'image_{variant}'
    for name, source in SOURCES.items():
        with source.open(newline='', encoding='utf-8-sig') as f:
            original = list(csv.DictReader(f))
        if not original:
            raise ValueError(f'Empty source: {source}')
        rows = []
        for row in original:
            image = source.parent / f'images_{variant}' / Path(row['image_linear']).name
            mask = source.parent / row['mask']
            if check_files and (not image.is_file() or not mask.is_file()):
                raise FileNotFoundError(f'Missing input or mask: {image}, {mask}')
            rows.append({'sample': row['sample'],
                         'split': 'val' if name == 'validation' else row['split'],
                         image_column: os.path.relpath(image, output),
                         'mask': os.path.relpath(mask, output)})
        suffix = '' if variant == 'grayworld_gamma' else '_norm_srgb'
        target = output / f'{name}{suffix}.csv'
        temporary = target.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        if target.exists() and target.read_bytes() == temporary.read_bytes():
            temporary.unlink()
        else:
            temporary.replace(target)
        print(f'{name}: {len(rows)} rows -> {target}')
    if addv2:
        _prepare_addv2(output, check_files=check_files)
    if addv3:
        _prepare_addv3(output, check_files=check_files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--defer-file-checks', action='store_true',
                        help='Let the mandatory training audit check files once instead')
    parser.add_argument('--variant', choices=('grayworld_gamma', 'norm_srgb'),
                        default='grayworld_gamma')
    parser.add_argument('--addv2', action='store_true',
                        help='Also prepare v1_addv2/generated as training data.')
    parser.add_argument('--addv3', action='store_true',
                        help='Also prepare v1_addv3/generated as training data.')
    args = parser.parse_args()
    prepare(check_files=not args.defer_file_checks, variant=args.variant,
            addv2=args.addv2, addv3=args.addv3)
