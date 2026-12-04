import csv
from pathlib import Path

import numpy as np
from PIL import Image

from maskpred.config import load_config
from maskpred.data import PairDataset, audit_dataset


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


def test_training_configs_select_distinct_image_columns():
    root = Path(__file__).resolve().parent
    shared = []
    for name in ('linear', 'linear_bilateral', 'linear_grayworld_bilateral',
                 'grayworld_gamma_bilateral', 'gamma_bilateral'):
        cfg = load_config(root / f'config_{name}.json')
        assert cfg.image_column == f'image_{name}'
        assert Path(cfg.split_csv).name == f'train_val_test_split_{name}.csv'
        shared.append({k: v for k, v in cfg.normalized().items()
                       if k not in ('split_csv', 'image_column', 'input_color_space')})
    assert all(config == shared[0] for config in shared)
