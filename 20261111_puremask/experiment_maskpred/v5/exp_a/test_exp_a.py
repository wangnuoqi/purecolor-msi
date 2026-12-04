import torch
import sys
from pathlib import Path
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from uv_residual import (UVResidualMLP, select_candidate_region,
                         uv_instance_relation_loss, relation_counts)


def test_full_image_relation_has_gradients_outside_any_d_candidate():
    torch.manual_seed(3)
    model = UVResidualMLP(reference_count=4)
    uv = torch.randn(1, 2, 4, 5, requires_grad=True)
    ids = torch.arange(20).reshape(1, 4, 5) % 3  # 0 is a color ID too
    output = model(uv)  # No D probability/mask argument exists.
    loss = uv_instance_relation_loss(output['relation_logits'], output['reference_indices'],
                                    ids, torch.ones(1, 1, 4, 5, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss)
    assert uv.grad.abs().sum() > 0
    assert model.pair[-1].weight.grad.abs().sum() > 0
    assert not hasattr(model, 'keep')


def test_pair_relation_is_symmetric():
    model = UVResidualMLP()
    x, y = torch.randn(7, 8), torch.randn(7, 8)
    torch.testing.assert_close(model.pair_logits(x, y), model.pair_logits(y, x))


class KnownColorRelation(nn.Module):
    """Perfect color oracle isolates grouping from learning quality."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Identity()

    def pair_logits(self, x, y):
        return (0.2 - (x-y).square().sum(-1)) * 30


def test_outside_colors_cannot_change_candidate_selection():
    model = KnownColorRelation()
    uv = torch.zeros(1, 2, 3, 5)
    uv[:, :, :, 3:] = 2
    d = torch.full((1, 1, 3, 5), .1)
    d[:, :, :, :3] = .8
    d[:, :, 0, 3] = .9  # Single intruding pixel from the second color.
    first = select_candidate_region(model, uv, d)
    uv[:, :, 1:, 3:] = 1000
    second = select_candidate_region(model, uv, d)
    assert torch.equal(first['final_mask'], second['final_mask'])
    assert first['final_mask'].sum() == 9
    assert not (first['final_mask'] & (d < .5)).any()
    for indices in first['representative_indices']:
        assert (d.flatten()[indices] >= .5).all()


def test_disconnected_same_color_areas_are_not_added():
    model = KnownColorRelation()
    # Color A totals 6 pixels but each component is 3; color B is connected 4.
    uv = torch.zeros(1, 2, 1, 12)
    uv[:, :, :, 4:8] = 2
    d = torch.tensor([[[[.8, .8, .8, .1, .8, .8, .8, .8, .1, .8, .8, .8]]]])
    out = select_candidate_region(model, uv, d)
    assert out['final_mask'].sum() == 4
    assert out['final_mask'][0, 0, 0, 4:8].all()


def test_empty_candidates_and_singleton():
    model = KnownColorRelation()
    uv, d = torch.zeros(2, 2, 2, 2), torch.zeros(2, 1, 2, 2)
    d[1, 0, 0, 0] = .5
    out = select_candidate_region(model, uv, d)
    assert out['final_mask'][0].sum() == 0
    assert out['final_mask'][1].sum() == 1


def test_group_limit_does_not_force_unsupported_colors_into_one_group():
    model = KnownColorRelation()
    uv = torch.tensor([[[[0., 2., 4.]], [[0., 2., 4.]]]])
    d = torch.ones(1, 1, 1, 3)
    out = select_candidate_region(model, uv, d, max_groups=1)
    assert out['group_budget_exhausted'] == [True]
    assert out['color_group_ids'].unique().numel() == 3
    assert out['final_mask'].sum() == 1


def test_relation_statistics_exclude_self_and_include_zero_ids():
    ids = torch.tensor([[[0, 0, 1]]])
    indices = torch.tensor([0, 1, 2])
    same = ids.flatten()[:, None] == ids.flatten()[None, :]
    logits = torch.where(same, 10., -10.).reshape(1, 1, 3, 3)
    assert relation_counts(logits, indices, ids).tolist() == [2, 4, 2, 0]
