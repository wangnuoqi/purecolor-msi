import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from maskpred import data, engine
from maskpred.config import Config
import prepare_manifests


@pytest.fixture
def split_csv(tmp_path):
    rows = []
    for index in range(10):
        image, mask = f'image_{index}.png', f'mask_{index}.png'
        pixels = np.full((8, 8, 3), 80, dtype=np.uint8)
        pixels[0, 0] = 0
        Image.fromarray(pixels).save(tmp_path / image)
        Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(tmp_path / mask)
        rows.append({'sample': str(index), 'split': 'train' if index < 8 else 'val',
                     'image_linear': image, 'mask': mask})
    path = tmp_path / 'split.csv'
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.mark.parametrize('warm', [False, True])
def test_audit_stats_each_file_only_once(split_csv, monkeypatch, warm):
    if warm:
        data.audit_dataset(split_csv, image_column='image_linear')
    counts = Counter()
    original = Path.stat

    def counted(path, *args, **kwargs):
        if path.suffix == '.png':
            counts[path.name] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', counted)
    result = data.audit_dataset(split_csv, image_column='image_linear')
    assert result['pixel_checked_samples'] == 8
    assert len(counts) == 20
    assert set(counts.values()) == {1}


def test_pixel_cache_invalidates_after_mask_change(split_csv):
    first = data.audit_dataset(split_csv, image_column='image_linear')
    assert data.audit_dataset(split_csv, image_column='image_linear') == first
    Image.fromarray(np.full((8, 8), 42, dtype=np.uint8)).save(split_csv.parent / 'mask_0.png')
    with pytest.raises(ValueError, match='Nonbinary mask'):
        data.audit_dataset(split_csv, image_column='image_linear')


def test_metadata_rejects_missing_or_directory_inputs(split_csv):
    image = split_csv.parent / 'image_0.png'
    image.unlink()
    with pytest.raises(FileNotFoundError):
        data.audit_dataset(split_csv, image_column='image_linear')
    image.mkdir()
    with pytest.raises(FileNotFoundError, match='Not a regular file'):
        data.audit_dataset(split_csv, image_column='image_linear')


def test_metadata_preserves_cross_split_symlink_detection(split_csv):
    image = split_csv.parent / 'image_9.png'
    image.unlink()
    image.symlink_to('image_0.png')
    result = data.audit_dataset(split_csv, check_pixels=False, image_column='image_linear')
    assert result['duplicate_image_cross_split'] == 1


def test_full_audit_checks_unsampled_mask(split_csv, monkeypatch):
    data.audit_dataset(split_csv, image_column='image_linear')
    # sample8 selects 0,1,2,3,5,6,7,9: row 4 must be checked in full mode.
    Image.fromarray(np.full((8, 8), 42, dtype=np.uint8)).save(split_csv.parent / 'mask_4.png')
    monkeypatch.setenv('V4_FULL_DATA_AUDIT', '1')
    with pytest.raises(ValueError, match='Nonbinary mask'):
        data.audit_dataset(split_csv, image_column='image_linear')


def test_protocol_reuses_audits_without_rescanning(split_csv, monkeypatch):
    cfg = Config(split_csv=str(split_csv), image_column='image_linear')
    expected = engine.protocol(cfg, 'rgb')
    audits = engine.collect_data_audits(cfg)

    def unexpected(*args, **kwargs):
        pytest.fail('protocol rescanned files after startup audit')

    monkeypatch.setattr(engine, 'audit_dataset', unexpected)
    assert engine.protocol(cfg, 'rgb', audits=audits) == expected


def test_training_reuses_startup_audits(split_csv, tmp_path, monkeypatch):
    cfg = Config(split_csv=str(split_csv), image_column='image_linear', workers=0,
                 width=4, hist_bins=2, hist_window=2, hist_stride=2, epochs=1)
    audits = engine.collect_data_audits(cfg)
    expected = engine.protocol(cfg, 'rgb', audits=audits)
    original_dataset = engine.PairDataset

    def unexpected(*args, **kwargs):
        pytest.fail('training rescanned files after startup audit')

    def checked_dataset(*args, **kwargs):
        assert kwargs.get('check_files') is False
        return original_dataset(*args, **kwargs)

    monkeypatch.setattr(engine, 'audit_dataset', unexpected)
    monkeypatch.setattr(engine, 'PairDataset', checked_dataset)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        engine.train(cfg, 'rgb', tmp_path / 'run', device='cpu', audits=audits)
    finally:
        torch.set_num_threads(threads)
    import json
    saved = json.loads((tmp_path / 'run' / 'protocol.json').read_text())
    assert saved['file_stats_sha256'] == expected['file_stats_sha256']
    assert (tmp_path / 'run' / 'latest.pt').exists()


def test_dataset_can_skip_redundant_existence_checks(split_csv, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('dataset rescanned paths after startup audit')

    monkeypatch.setattr(Path, 'is_file', unexpected)
    dataset = data.PairDataset(split_csv, 'train', image_column='image_linear', check_files=False)
    assert len(dataset) == 8
    assert dataset[0]['rgb'].shape == (3, 8, 8)
    Image.fromarray(np.full((8, 8), 42, dtype=np.uint8)).save(split_csv.parent / 'mask_0.png')
    with pytest.raises(ValueError, match='Nonbinary mask'):
        dataset[0]


def test_prepare_can_defer_checks_to_training_audit(split_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_manifests, 'BASE', tmp_path)
    monkeypatch.setattr(prepare_manifests, 'SOURCES', {'v1': split_csv})

    def unexpected(*args, **kwargs):
        pytest.fail('manifest generation duplicated training file checks')

    monkeypatch.setattr(Path, 'is_file', unexpected)
    prepare_manifests.prepare(check_files=False)
    assert (tmp_path / 'manifests' / 'v1.csv').exists()


def test_cli_shares_one_startup_audit_with_training(split_csv, tmp_path, monkeypatch):
    import sys
    import train as cli

    cfg = Config(split_csv=str(split_csv), image_column='image_linear')
    collected = []
    trained = []

    def collect(config):
        audits = engine.collect_data_audits(config)
        collected.append(audits)
        return audits

    def train(config, variant, output, **kwargs):
        assert len(collected) == 1
        assert kwargs['audits'] is collected[0]
        trained.append(variant)

    monkeypatch.setenv('WORLD_SIZE', '2')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    monkeypatch.setattr(sys, 'argv', ['train.py', '--experiment', 'exp-a'])
    monkeypatch.setattr(cli, '__file__', str(tmp_path / 'train.py'))
    monkeypatch.setattr(cli, 'load_config', lambda path: cfg)
    monkeypatch.setattr(cli, 'collect_data_audits', collect)
    monkeypatch.setattr(cli, 'train', train)
    monkeypatch.setattr(cli.distributed, 'init_nccl', lambda: torch.device('cpu'))
    monkeypatch.setattr(cli.distributed, 'close', lambda: None)
    monkeypatch.setattr(torch.distributed, 'barrier', lambda: None)
    threads = torch.get_num_threads()
    try:
        cli.main()
    finally:
        torch.set_num_threads(threads)
    assert trained == ['rgb']
