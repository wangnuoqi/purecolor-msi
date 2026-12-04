import unittest


class UVRelationTest(unittest.TestCase):
    def test_only_one_by_one_embedding_branch_and_relation_head_shape(self):
        import torch
        from torch import nn
        from model import ARCHITECTURE, UVRelation

        model = UVRelation(embedding_dim=8, hidden=32).eval()
        convs = [layer for layer in model.embedding.modules()
                 if isinstance(layer, nn.Conv2d)]
        self.assertEqual(ARCHITECTURE, "v7_c_uv_1x1_bilateral_v1")
        self.assertEqual(len(convs), 1)
        self.assertEqual(convs[0].kernel_size, (1, 1))
        self.assertEqual(convs[0].in_channels, 2)
        output = model(torch.rand(2, 2, 9, 11),
                       reference_indices=torch.tensor([[0, 1], [2, 3]]))
        self.assertEqual(tuple(output["uv_embedding"].shape), (2, 8, 9, 11))
        self.assertEqual(tuple(output["relation_logits"].shape), (2, 9, 11, 2))


if __name__ == "__main__":
    unittest.main()
