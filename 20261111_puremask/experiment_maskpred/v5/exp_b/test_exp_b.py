import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from uv_residual import (UVResidualMLP, relation_counts,
                         sample_instance_references, uv_instance_relation_loss)


def test_instance_sampler_covers_every_id_including_zero_and_pads_batches():
    ids = torch.tensor([[[0, 0, 4], [4, 9, 9]], [[7, 7, 7], [7, 7, 7]]])
    refs, valid = sample_instance_references(ids)
    assert refs.shape == (2, 3)
    assert valid.tolist() == [[True, True, True], [True, False, False]]
    for row in range(2):
        chosen_ids = ids[row].flatten()[refs[row, valid[row]]]
        assert set(chosen_ids.tolist()) == set(torch.unique(ids[row]).tolist())


def test_explicit_reference_forward_and_loss_ignore_padding():
    torch.manual_seed(17)
    ids = torch.tensor([[[0, 0, 1], [1, 2, 2]], [[5, 5, 5], [5, 5, 5]]])
    refs, ref_valid = sample_instance_references(ids)
    model = UVResidualMLP(embedding_dim=4, hidden=8)
    uv = torch.randn(2, 2, 2, 3)
    out = model(uv, refs, ref_valid)
    assert out["relation_logits"].shape == (2, 2, 3, 3)
    valid = torch.ones((2, 1, 2, 3), dtype=torch.bool)
    loss = uv_instance_relation_loss(out["relation_logits"], refs, ids, valid, ref_valid)
    assert torch.isfinite(loss)
    counts = relation_counts(out["relation_logits"], refs, ids, ref_valid)
    assert counts[0] + counts[1] == (6 * 3 - 3) + (6 - 1)


def test_id_sampler_can_supply_more_than_legacy_reference_count():
    ids = torch.arange(80).reshape(1, 8, 10)
    refs, valid = sample_instance_references(ids)
    model = UVResidualMLP(reference_count=4)
    output = model(torch.randn(1, 2, 8, 10), refs, valid)
    assert output["relation_logits"].shape[-1] == 80
    assert valid.all()
