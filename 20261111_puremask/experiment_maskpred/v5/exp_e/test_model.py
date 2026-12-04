import unittest

import torch

from model import MultiScaleUVRelation, sample_relation_pairs


class SparsePairTests(unittest.TestCase):
    def test_pairs_are_labeled_by_same_or_different_instance_id(self):
        ids = torch.tensor([[[0, 0, 4, 4], [9, 9, 9, 9]]])
        pairs, targets, valid = sample_relation_pairs(ids, pairs_per_class=128)
        labels = ids.flatten(1)
        first = labels.gather(1, pairs[..., 0])
        second = labels.gather(1, pairs[..., 1])
        self.assertTrue(torch.all((first == second)[valid] == targets[valid].bool()))
        self.assertEqual(int((targets[valid] == 1).sum()), 128)
        self.assertEqual(int((targets[valid] == 0).sum()), 128)

    def test_positive_pairs_cover_multiple_pixels_inside_an_id(self):
        ids = torch.tensor([[[3, 3, 3, 3, 8, 8, 8, 8]]])
        pairs, targets, valid = sample_relation_pairs(ids, pairs_per_class=64)
        positive_endpoints = pairs[0, :64].flatten()
        self.assertGreaterEqual(torch.unique(positive_endpoints).numel(), 4)
        self.assertTrue(torch.all(targets[0, :64] == 1))
        self.assertTrue(torch.all(valid))

    def test_sparse_pair_loss_backpropagates_through_multiscale_model(self):
        model = MultiScaleUVRelation(embedding_dim=4, branch_width=4, pair_hidden=8)
        rgb = torch.rand(2, 3, 4, 5)
        ids = torch.arange(40).reshape(2, 4, 5) % 4
        output = model(rgb, ids, pairs_per_class=32)
        output['loss'].backward()
        self.assertTrue(torch.isfinite(output['loss']))
        self.assertGreater(float(model.center[0].weight.grad.abs().sum()), 0)


if __name__ == '__main__':
    unittest.main()
