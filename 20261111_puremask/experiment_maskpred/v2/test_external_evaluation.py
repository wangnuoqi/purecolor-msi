import csv

import numpy as np
from PIL import Image

from test_external_models import ExternalManifestDataset, per_image_scores
from maskpred.features import valid_pixels


def test_external_manifest_reads_model_input_and_mask_for_per_input_validity(tmp_path):
    (tmp_path / 'images').mkdir()
    rgb = np.full((4, 6, 3), 128, dtype=np.uint8)
    mask = np.zeros((4, 6), dtype=np.uint8)
    mask[:, :3] = 255
    Image.fromarray(rgb).save(tmp_path / 'images/input.png')
    Image.fromarray(np.zeros_like(rgb)).save(tmp_path / 'images/linear.png')
    Image.fromarray(mask).save(tmp_path / 'images/mask.png')
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample', 'image_linear', 'mask', 'image_linear_bilateral'])
        writer.writeheader()
        writer.writerow({'sample': 'sample_1', 'image_linear': 'images/linear.png',
                         'mask': 'images/mask.png', 'image_linear_bilateral': 'images/input.png'})

    dataset = ExternalManifestDataset(manifest, 'image_linear_bilateral')
    item = dataset[0]

    assert item['sample'] == 'sample_1'
    assert tuple(item['rgb'].shape) == (3, 4, 6)
    assert tuple(item['target'].shape) == (1, 4, 6)
    assert float(item['target'].sum()) == 12
    assert valid_pixels(item['rgb'][None]).all()
    assert not valid_pixels(item['rgb'][None] * 0).any()


def test_external_per_image_scores_respect_only_valid_pixels():
    truth = np.array([[True, True, False]])
    pred = np.array([[True, False, True]])
    valid = np.array([[True, True, False]])

    scores = per_image_scores(pred, truth, valid)

    assert scores['iou'] == 0.5
    assert scores['precision'] == 1.0
    assert scores['recall'] == 0.5
    assert scores['area_mae_pp'] == 50.0
