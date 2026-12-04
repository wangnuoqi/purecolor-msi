from pathlib import Path
from types import SimpleNamespace

import torch

from maskpred.config import load_config
from maskpred import engine
from maskpred.engine import build_model
from maskpred.models import aggregate_candidates
from maskpred.objectives import exp_c_loss
from train import EXPERIMENT_GPUS


def test_candidate_aggregation_selects_largest_predicted_pure_group():
    pure = torch.ones(1, 1, 1, 4)
    group_logits = torch.tensor([[[[20., -20., -20., -20.]],
                                  [[-20., 20., 20., 20.]]]])
    valid = torch.ones(1, 1, 1, 4, dtype=torch.bool)

    selected, candidates, areas, weights, _assignments = aggregate_candidates(
        pure, group_logits, valid, temperature=0.05, hard=True
    )

    assert torch.allclose(areas, torch.tensor([[1., 3.]]), atol=1e-5)
    assert weights.argmax(dim=1).item() == 1
    assert torch.allclose(selected.flatten(), torch.tensor([0., 1., 1., 1.]), atol=1e-6)
    assert torch.allclose(candidates.sum(dim=1, keepdim=True), pure, atol=1e-6)


def test_exp_c_model_returns_candidate_map_and_largest_candidate_mask():
    cfg = load_config(Path(__file__).with_name('config_exp_c.json'))
    model = build_model('rgb', cfg)
    model.train()
    rgb = torch.full((2, 3, 48, 64), 0.4)
    outputs = model(rgb)

    assert set(('pure_logits', 'max_logits', 'candidate_assignments',
                'candidate_areas', 'selection_weights')).issubset(outputs)
    assert outputs['pure_logits'].shape == (2, 1, 48, 64)
    assert outputs['max_logits'].shape == (2, 1, 48, 64)
    assert outputs['candidate_assignments'].shape == (2, cfg.candidate_slots, 48, 64)
    assert outputs['candidate_areas'].shape == (2, cfg.candidate_slots)
    assert outputs['selection_weights'].shape == (2, cfg.candidate_slots)

    model.eval()
    with torch.inference_mode():
        inferred = model(rgb)
    assert torch.all(inferred['selection_weights'].sum(dim=1) == 1)
    assert torch.all((inferred['selection_weights'] == 0) |
                     (inferred['selection_weights'] == 1))


def test_same_winner_mask_supervises_both_heads_and_backpropagates():
    cfg = load_config(Path(__file__).with_name('config_exp_c.json'))
    model = build_model('rgb', cfg)
    rgb = torch.full((2, 3, 48, 64), 0.45)
    target = torch.zeros(2, 1, 48, 64)
    target[:, :, 10:38, 15:49] = 1
    outputs = model(rgb)
    valid = torch.ones_like(target, dtype=torch.bool)

    loss, components = exp_c_loss(
        outputs, target, valid,
        pure_aux_weight=cfg.pure_aux_weight,
        group_compact_weight=cfg.group_compact_weight,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert {'max_mask', 'pure_positive', 'group_compactness'} <= set(components)
    assert model.head.weight.grad is not None
    assert model.candidate_group_head.weight.grad is not None


def test_exp_c_uses_same_training_data_validation_and_optimizer_settings_as_exp_b():
    root = Path(__file__).resolve().parent
    exp_b = load_config(root / 'config_exp_b.json')
    exp_c = load_config(root / 'config_exp_c.json')

    assert exp_c.split_csv == exp_b.split_csv
    assert exp_c.additional_train_csv == exp_b.additional_train_csv
    assert exp_c.validation_csv == exp_b.validation_csv
    assert exp_c.image_column == exp_c.additional_train_image_column == 'image_linear'
    for field in ('validation_image_column', 'epochs', 'batch_size', 'workers',
                  'learning_rate', 'min_learning_rate', 'weight_decay', 'width',
                  'hist_bins', 'hist_window', 'hist_stride', 'threshold',
                  'amp', 'grad_clip', 'pin_memory'):
        assert getattr(exp_c, field) == getattr(exp_b, field)
    assert exp_c.candidate_slots >= 2
    assert EXPERIMENT_GPUS['exp-c'] == '2,3'


def test_exp_c_pass_receives_configured_auxiliary_loss_weights(monkeypatch):
    seen = {}

    def fake_exp_c_loss(outputs, target, valid, pure_aux_weight, group_compact_weight):
        seen['weights'] = (pure_aux_weight, group_compact_weight)
        return outputs['max_logits'].sum() * 0, {}

    class CandidateModel(torch.nn.Module):
        def forward(self, rgb):
            logits = torch.zeros_like(rgb[:, :1])
            return {
                'max_logits': logits,
                'pure_logits': logits,
                'candidate_assignments': torch.full(
                    (rgb.shape[0], 4, *rgb.shape[-2:]), .25),
            }

    monkeypatch.setattr(engine, 'exp_c_loss', fake_exp_c_loss)
    cfg = SimpleNamespace(pure_aux_weight=.7, group_compact_weight=.09)
    batch = {
        'rgb': torch.full((1, 3, 8, 8), .4),
        'target': torch.zeros(1, 1, 8, 8),
    }

    engine._pass(CandidateModel(), [batch], torch.device('cpu'),
                 input_color_space='linear_rgb', cfg=cfg)

    assert seen['weights'] == (.7, .09)

