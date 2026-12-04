from pathlib import Path

from maskpred.config import load_config


BASE = Path(__file__).resolve().parent


def test_exp_k_matches_exp_d_protocol_but_uses_v3_training_manifest():
    d = load_config(BASE / 'config_exp_d.json').normalized()
    k = load_config(BASE / 'config_exp_k.json').normalized()
    assert k['split_csv'].endswith('/manifests/v1_addv3_norm_srgb.csv')
    assert 'additional_train_csv' not in k
    assert k['validation_csv'] == d['validation_csv']
    for field in ('image_column', 'validation_image_column', 'input_color_space',
                  'seed', 'epochs', 'batch_size', 'workers', 'learning_rate',
                  'min_learning_rate', 'weight_decay', 'width', 'hist_bins',
                  'hist_window', 'hist_stride', 'threshold', 'amp', 'grad_clip',
                  'pin_memory', 'color_relations', 'relation_anchors',
                  'relation_loss_weight'):
        assert k[field] == d[field], field


def test_v3_manifest_has_expected_training_pool_size():
    manifest = BASE / 'manifests/v1_addv3_norm_srgb.csv'
    assert manifest.is_file()
    # Header plus the 10,000 generated v1_addv3 samples.
    assert sum(1 for _ in manifest.open(encoding='utf-8')) == 10001
