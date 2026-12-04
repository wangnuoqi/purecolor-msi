import torch

from maskpred.objectives import instance_group_loss


def test_instance_group_loss_rejects_collapsing_all_instances_into_one_group():
    assignments = torch.tensor([[[[0.95, 0.95]], [[0.05, 0.05]]]])
    instance_ids = torch.tensor([[[1, 2]]])
    valid = torch.ones(1, 1, 2, dtype=torch.bool)

    collapsed = instance_group_loss(assignments, instance_ids, valid)
    separated = instance_group_loss(
        torch.tensor([[[[0.95, 0.05]], [[0.05, 0.95]]]]), instance_ids, valid)

    assert collapsed > separated
