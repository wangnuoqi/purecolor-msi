"""One CSV and one filtered RGB source for every model; no image resampling."""
import csv
import hashlib
import json
import os
import stat as stat_module
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_rows(split_csv, image_column='image_gamma_bilateral', check_files=True):
    split_csv = Path(split_csv).resolve()
    with split_csv.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if image_column not in (
            'image_grayworld_gamma', 'image_norm_srgb', 'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral',
            'image_linear_grayworld_bilateral', 'image_grayworld_gamma_bilateral',
        ):
            raise ValueError(f'Unsupported image column: {image_column}')
        if not {'sample', image_column, 'mask'}.issubset(reader.fieldnames or []):
            raise ValueError(f'CSV requires sample,{image_column},mask')
        rows = list(reader)
    seen = set()
    for r in rows:
        r['image'] = r[image_column]
        if not r.get('split'):
            r['split'] = 'val'
        if r['split'] == 'validation':
            r['split'] = 'val'
        if r['split'] not in ('train', 'val', 'test'):
            raise ValueError(f"Unknown split: {r['split']}")
        if r['sample'] in seen:
            raise ValueError(f"Duplicate sample: {r['sample']}")
        seen.add(r['sample'])
        if check_files:
            for name in ('image', 'mask'):
                if not (split_csv.parent / r[name]).is_file():
                    raise FileNotFoundError(split_csv.parent / r[name])
    if not rows:
        raise ValueError('Empty split CSV')
    return rows


class PairDataset(Dataset):
    def __init__(self, split_csv, split, seed=20261117, augment=False, limit=None,
                 image_column='image_gamma_bilateral', check_files=True):
        self.csv = Path(split_csv).resolve()
        self.rows = [r for r in read_rows(self.csv, image_column, check_files=check_files)
                     if r['split'] == split]
        if limit:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError(f'No {split} samples in {self.csv}')
        self.seed, self.augment, self.epoch = seed, augment, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        with Image.open(self.csv.parent / r['image']) as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.uint8).copy()
        with Image.open(self.csv.parent / r['mask']) as im:
            target = np.asarray(im.convert('L'), dtype=np.uint8).copy()
        instance_ids = None
        if r.get('instance_ids'):
            with Image.open(self.csv.parent / r['instance_ids']) as im:
                instance_ids = np.asarray(im.convert('L'), dtype=np.uint8).copy()
        if rgb.shape[:2] != target.shape:
            raise ValueError(f"Image/mask size mismatch: {r['sample']}")
        if not np.isin(target, (0, 1, 255)).all():
            raise ValueError(f"Nonbinary mask: {r['sample']}")
        if instance_ids is not None and instance_ids.shape != target.shape:
            raise ValueError(f"Instance/image size mismatch: {r['sample']}")
        # Per-sample, per-epoch deterministic flips, independent of workers/model RNG.
        if self.augment:
            digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{r['sample']}".encode()).digest()
            if digest[0] & 1:
                rgb, target = rgb[:, ::-1], target[:, ::-1]
                if instance_ids is not None: instance_ids = instance_ids[:, ::-1]
            if digest[1] & 1:
                rgb, target = rgb[::-1], target[::-1]
                if instance_ids is not None: instance_ids = instance_ids[::-1]
        result = {'rgb': torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255,
                'target': torch.from_numpy((target > 0).copy()).unsqueeze(0).float(),
                'sample': r['sample']}
        result['instance_ids'] = torch.from_numpy((instance_ids if instance_ids is not None else (target > 0)).copy()).long()
        return result


class CombinedPairDataset(Dataset):
    """Concatenate pair datasets and propagate per-epoch augmentation state."""
    def __init__(self, datasets):
        self.datasets = list(datasets)
        if not self.datasets:
            raise ValueError('At least one pair dataset is required')
        self.rows = [row for dataset in self.datasets for row in dataset.rows]
        samples = [row['sample'] for row in self.rows]
        if len(samples) != len(set(samples)):
            raise ValueError('Training sources contain duplicate sample names')
        self.cumulative_sizes = []
        total = 0
        for dataset in self.datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)

    def set_epoch(self, epoch):
        for dataset in self.datasets:
            dataset.set_epoch(epoch)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        dataset_index = bisect_right(self.cumulative_sizes, index)
        offset = 0 if dataset_index == 0 else self.cumulative_sizes[dataset_index - 1]
        return self.datasets[dataset_index][index - offset]


def epoch_indices(length, seed, epoch):
    generator = torch.Generator().manual_seed(seed + epoch)
    return torch.randperm(length, generator=generator).tolist()


def distributed_indices(length, seed, epoch, rank, world_size, shuffle=True):
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError('Invalid distributed rank/world size')
    indices = epoch_indices(length, seed, epoch) if shuffle else list(range(length))
    return indices[rank::world_size]


def _audit_pixels(path, rows, check_pixels=True):
    sizes = Counter()
    selected = {i * (len(rows)-1) // min(7, max(1, len(rows)-1))
                for i in range(min(8, len(rows)))}
    for row_index, row in enumerate(rows):
        if check_pixels != 'full' and row_index not in selected:
            continue
        with Image.open(path.parent / row['image']) as im:
            shape = im.size
        with Image.open(path.parent / row['mask']) as im:
            if im.size != shape:
                raise ValueError(f"Size mismatch: {row['sample']}")
            if not np.isin(np.asarray(im.convert('L')), (0, 1, 255)).all():
                raise ValueError(f"Nonbinary mask: {row['sample']}")
        sizes[f'{shape[0]}x{shape[1]}'] += 1
        if check_pixels == 'full' and (row_index + 1) % 1000 == 0:
            print(f'Data audit pixels: {path.name} {row_index + 1}/{len(rows)}', flush=True)
    return dict(sizes)


def _audit_dataset_uncached(split_csv, check_pixels=True, image_column='image_gamma_bilateral',
                            rows=None):
    path = Path(split_csv).resolve()
    if rows is None:
        rows = read_rows(path, image_column, check_files=False)
    file_stats = hashlib.sha256()
    image_splits = defaultdict(set)
    resolved_parents = {}
    started = time.monotonic()
    print(f'Data audit metadata: {path.name} 0/{len(rows)}', flush=True)
    for row_index, row in enumerate(rows):
        for key in ('image', 'mask'):
            original_path = path.parent / row[key]
            parent = original_path.parent
            if parent not in resolved_parents:
                resolved_parents[parent] = parent.resolve()
            # Avoid repeatedly traversing the manifest's ../../ directory chain.
            file_path = resolved_parents[parent] / original_path.name
            stat = file_path.stat()
            if not stat_module.S_ISREG(stat.st_mode):
                raise FileNotFoundError(f'Not a regular file: {file_path}')
            file_stats.update(f"{row['sample']}:{key}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
            if key == 'image':
                image_path = file_path
        # Resolve shared directory components once (important for /mnt/d on WSL),
        # while retaining the original cross-split symlink detection.
        canonical = (image_path.resolve() if os.path.islink(image_path)
                     else image_path)
        image_splits[str(canonical)].add(row['split'])
        if (row_index + 1) % 1000 == 0 or row_index + 1 == len(rows):
            print(f'Data audit metadata: {path.name} {row_index + 1}/{len(rows)} '
                  f'({time.monotonic() - started:.1f}s)', flush=True)
    manifest = path.parent / 'manifest.csv'
    source_splits = defaultdict(set)
    if manifest.exists():
        sample_split = {r['sample']: r['split'] for r in rows}
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row['sample'] not in sample_split:
                    continue
                for key, value in row.items():
                    if key.startswith('source_') and key.endswith('_image') and value:
                        source_splits[value].add(sample_split[row['sample']])
    overlap = {k: sorted(v) for k, v in source_splits.items() if len(v) > 1}
    return {'split_csv': str(path), 'image_column': image_column,
            'split_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'file_stats_sha256': file_stats.hexdigest(),
            'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
            'counts': dict(Counter(r['split'] for r in rows)),
            'sizes': _audit_pixels(path, rows, check_pixels) if check_pixels else {},
            'duplicate_image_cross_split': sum(len(v) > 1 for v in image_splits.values()),
            'source_cross_split_count': len(overlap), 'source_cross_split': overlap,
            'independent_source_split': not bool(overlap) if manifest.exists() else None,
            'source_audit_note': 'Existing split is used unchanged; source overlap limits generalization claims.'}


def same_native_sizes(first, second):
    """Whether two audit size counters contain the same image dimensions."""
    return bool(first) and bool(second) and set(first) == set(second)


def audit_dataset(split_csv, check_pixels=True, image_column='image_gamma_bilateral'):
    """Check file metadata; cache evenly spaced pixel samples (full audit opt-in)."""
    full = os.environ.get('V4_FULL_DATA_AUDIT') == '1'
    if not check_pixels:
        return _audit_dataset_uncached(split_csv, False, image_column)
    path = Path(split_csv).resolve()
    rows = read_rows(path, image_column, check_files=False)
    metadata = _audit_dataset_uncached(path, False, image_column, rows=rows)
    mode = 'full' if full else 'sample8'
    key = {k: metadata[k] for k in ('split_sha256', 'file_stats_sha256', 'manifest_sha256')}
    key.update(image_column=image_column, mode=mode)
    cache = Path(split_csv).with_suffix('.audit_cache.json')
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get('key') == key:
            print(f'Data audit cache hit: {split_csv}', flush=True)
            return saved['audit']
    print(f'Data audit {mode}: {split_csv}', flush=True)
    result = {**metadata, 'sizes': _audit_pixels(path, rows, 'full' if full else True)}
    result['pixel_check_mode'] = mode
    result['pixel_checked_samples'] = sum(result['sizes'].values())
    temporary = cache.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({'key': key, 'audit': result}, indent=2)+'\n')
    temporary.replace(cache)
    return result
