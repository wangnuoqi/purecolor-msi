import csv
from pathlib import Path

import numpy as np
from PIL import Image

from maskpred.config import load_config
from maskpred.data import CombinedPairDataset, PairDataset, audit_dataset


def test_two_image_columns_share_one_mask(tmp_path: Path):
    Image.fromarray(np.full((48, 64, 3), 10, dtype=np.uint8)).save(tmp_path / 'linear.png')
    Image.fromarray(np.full((48, 64, 3), 150, dtype=np.uint8)).save(tmp_path / 'gamma.png')
    Image.fromarray(np.full((48, 64), 255, dtype=np.uint8)).save(tmp_path / 'mask.png')
    with (tmp_path / 'split.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample', 'split', 'image_linear', 'image_linear_bilateral', 'image_gamma_bilateral', 'mask'])
        writer.writeheader()
        writer.writerow({'sample': 'a', 'split': 'train', 'image_linear': 'linear.png',
                         'image_linear_bilateral': 'linear.png',
                         'image_gamma_bilateral': 'gamma.png', 'mask': 'mask.png'})

    linear = PairDataset(tmp_path / 'split.csv', 'train', image_column='image_linear_bilateral')[0]
    gamma = PairDataset(tmp_path / 'split.csv', 'train', image_column='image_gamma_bilateral')[0]

    assert float(linear['rgb'].mean()) < float(gamma['rgb'].mean())
    assert np.array_equal(linear['target'].numpy(), gamma['target'].numpy())
    assert audit_dataset(tmp_path / 'split.csv', image_column='image_linear_bilateral')['sizes'] == {'64x48': 1}


def test_exp_a_uses_v1_linear_input_and_shared_training_settings():
    root = Path(__file__).resolve().parent
    cfg = load_config(root / 'config_exp_a.json')
    assert cfg.image_column == 'image_linear'
    assert Path(cfg.split_csv).as_posix().endswith(
        'data/v1/generated_linearraw/train_val_test_split_linear.csv')
    assert cfg.input_color_space == 'linear_rgb'
    assert cfg.epochs == 100
    assert cfg.batch_size == 8
    assert Path(cfg.validation_csv).as_posix().endswith(
        'data/v2/syndata/inputs_500/manifest.csv')
    assert cfg.validation_image_column == 'image_linear'


def test_manifest_without_split_column_is_used_as_validation_set(tmp_path: Path):
    Image.fromarray(np.full((48, 64, 3), 80, dtype=np.uint8)).save(tmp_path / 'input.png')
    Image.fromarray(np.full((48, 64), 255, dtype=np.uint8)).save(tmp_path / 'mask.png')
    with (tmp_path / 'manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample', 'image_linear', 'mask'])
        writer.writeheader()
        writer.writerow({'sample': 'external_1', 'image_linear': 'input.png', 'mask': 'mask.png'})

    dataset = PairDataset(tmp_path / 'manifest.csv', 'val', image_column='image_linear')

    assert len(dataset) == 1
    assert dataset[0]['sample'] == 'external_1'
    assert audit_dataset(tmp_path / 'manifest.csv', image_column='image_linear')['counts'] == {'val': 1}


def test_exp_b_config_combines_v1_and_v1_add_training_sources():
    root = Path(__file__).resolve().parent
    exp_a = load_config(root / 'config_exp_a.json')
    exp_b = load_config(root / 'config_exp_b.json')

    assert exp_a.additional_train_csv == ''
    assert exp_b.split_csv == exp_a.split_csv
    assert exp_b.additional_train_csv.endswith(
        '/data/v1_add/generated_exp_b/train_val_test_split_linear.csv')
    assert exp_b.image_column == exp_b.additional_train_image_column == 'image_linear'
    assert exp_b.validation_csv == exp_a.validation_csv
    assert exp_b.validation_image_column == 'image_linear'


def test_combined_dataset_reads_train_rows_from_both_csvs(tmp_path: Path):
    datasets = []
    for source, value in (('old', 30), ('new', 180)):
        source_dir = tmp_path / source
        source_dir.mkdir()
        Image.fromarray(np.full((48, 64, 3), value, dtype=np.uint8)).save(source_dir / 'input.png')
        Image.fromarray(np.full((48, 64), 255, dtype=np.uint8)).save(source_dir / 'mask.png')
        with (source_dir / 'split.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['sample', 'split', 'image_linear', 'mask'])
            writer.writeheader()
            writer.writerow({'sample': source, 'split': 'train',
                             'image_linear': 'input.png', 'mask': 'mask.png'})
        datasets.append(PairDataset(source_dir / 'split.csv', 'train', augment=True,
                                    image_column='image_linear'))

    combined = CombinedPairDataset(datasets)
    combined.set_epoch(3)
    samples = [combined[i]['sample'] for i in range(len(combined))]

    assert samples == ['old', 'new']
    assert [row['sample'] for row in combined.rows] == samples
