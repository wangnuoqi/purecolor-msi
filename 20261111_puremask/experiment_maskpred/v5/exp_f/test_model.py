import unittest

import torch

from model import ARCHITECTURE, PatternRelation, make_group_ids, pixel_uv_luminance
from exp_e.model import sample_relation_pairs


class PatternRelationTest(unittest.TestCase):
    def test_sampler_supports_more_negative_than_positive_pairs(self):
        groups = torch.tensor([[[0, 0, 1, 1], [2, 2, 3, 3]]])
        pairs, targets, valid = sample_relation_pairs(
            groups, pairs_per_class=3, negative_pairs_per_class=5)
        self.assertEqual(pairs.shape, (1, 8, 2))
        self.assertEqual(int((targets[valid] == 1).sum()), 3)
        self.assertEqual(int((targets[valid] == 0).sum()), 5)

    def test_whole_pattern_is_one_group_without_merging_plain_colors(self):
        ids = torch.tensor([[[1, 1, 5, 6], [2, 2, 7, 8]]])
        pattern = torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1]]]).bool()
        groups = make_group_ids(ids, pattern)
        self.assertEqual(groups[0, 0, 0].item(), 1)
        self.assertEqual(groups[0, 1, 0].item(), 2)
        self.assertEqual(torch.unique(groups[pattern]).numel(), 1)
        self.assertNotEqual(groups[pattern][0].item(), groups[0, 0, 0].item())

    def test_context_and_pair_loss_receive_gradients(self):
        model = PatternRelation(embedding_dim=8, branch_width=8, pair_hidden=16)
        self.assertEqual(model.center[0].in_channels, 3)
        self.assertEqual(model.center[0].kernel_size, (1, 1))
        self.assertEqual(model.local[0].kernel_size, (3, 3))
        self.assertEqual(model.context7[0].kernel_size, (7, 7))
        self.assertEqual(model.fuse.in_channels, 8 * 3)
        rgb = torch.rand(1, 3, 48, 64)
        ids = torch.arange(48 * 64).reshape(1, 48, 64) % 4
        pattern = torch.zeros_like(ids, dtype=torch.bool)
        pattern[:, 8:40, 10:54] = True
        output = model(rgb, make_group_ids(ids, pattern), pairs_per_class=32)
        output["loss"].backward()
        self.assertEqual(output["embedding"].shape, (1, 8, 48, 64))
        self.assertTrue(torch.isfinite(output["loss"]).item())
        self.assertGreater(float(model.context7[0].weight.grad.abs().sum()), 0)
        self.assertEqual(ARCHITECTURE, "exp_f_multiscale_pattern_groups_v6")

    def test_neutral_black_and_gray_have_same_uv_but_distinct_linear_luminance(self):
        rgb = torch.tensor([[[[0.0, 0.3]], [[0.0, 0.3]], [[0.0, 0.3]]]])
        features = pixel_uv_luminance(rgb)
        self.assertEqual(features.shape, (1, 3, 1, 2))
        self.assertTrue(torch.allclose(features[0, :2, 0, 0],
                                       features[0, :2, 0, 1], atol=1e-5))
        self.assertLess(features[0, 2, 0, 0], features[0, 2, 0, 1])


if __name__ == "__main__":
    unittest.main()
