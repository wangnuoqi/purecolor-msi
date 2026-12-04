import torch

from maskpred.config import load_config
from maskpred.engine import _pass, build_model
from maskpred.features import valid_pixels
from maskpred.objectives import masked_loss
from maskpred.relations import uv_instance_relation_loss


def test_exp_j_uses_rgb_uv_product_and_instance_id_training_supervision():
    torch.set_num_threads(1)
    cfg = load_config('config_exp_j.json')
    model = build_model('rgb', cfg)
    rgb = torch.rand(1, 3, 32, 40) * 0.7 + 0.1
    output = model(rgb)

    assert 'relation_indices' not in output
    assert 'uv_embedding' in output
    assert 'uv_reference' in output
    assert output['uv_probability'].shape == (1, 1, 32, 40)
    expected_reference = (output['uv_embedding'] * output['rgb_probability'] * valid_pixels(rgb, 'srgb')).sum((2, 3), keepdim=True)
    expected_reference = expected_reference / (output['rgb_probability'] * valid_pixels(rgb, 'srgb')).sum((2, 3), keepdim=True).clamp_min(1e-6)
    assert torch.allclose(output['uv_reference'], expected_reference, atol=1e-5)
    assert torch.allclose(
        output['fused_probability'],
        output['rgb_probability'] * output['uv_probability'],
        atol=1e-6,
    )

    valid = valid_pixels(rgb, 'srgb')
    ids = torch.zeros(1, 32, 40, dtype=torch.long)
    ids[:, 4:28, 4:20] = 1
    ids[:, 4:28, 20:36] = 2
    from maskpred.objectives import uv_instance_prototype_loss
    instance_loss = uv_instance_prototype_loss(output['uv_embedding'], ids, valid)
    assert instance_loss > 0

    target = torch.zeros(1, 1, 32, 40)
    target[:, :, 4:28, 4:20] = 1
    result = _pass(
        model,
        [{'rgb': rgb, 'target': target, 'instance_ids': ids}],
        torch.device('cpu'),
        optimizer=torch.optim.AdamW(model.parameters()),
        cfg=cfg,
        input_color_space='srgb',
    )
    assert result['loss'] > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    validation = _pass(
        model,
        [{'rgb': rgb, 'target': target, 'instance_ids': ids}],
        torch.device('cpu'),
        cfg=cfg,
        input_color_space='srgb',
        return_metrics=True,
    )
    assert validation[0]['count'] == 1
    assert 0 <= validation[0]['iou'] <= 1
    assert 'uv_positive_mean' not in validation[0]

