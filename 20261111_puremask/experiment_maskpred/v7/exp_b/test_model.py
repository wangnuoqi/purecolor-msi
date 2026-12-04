import unittest

class ContextUVRelationTest(unittest.TestCase):
    def test_parallel_1_3_5_views_preserve_embedding_and_relation_shapes(self):
        from model import ARCHITECTURE, ContextUVRelation
        import torch

        model = ContextUVRelation(embedding_dim=8, hidden=32).eval()
        self.assertEqual(ARCHITECTURE, "v7_b_uv_multiscale_1_3_5_v1")
        self.assertEqual(model.embedding.center.kernel_size, (1, 1))
        self.assertEqual(model.embedding.local.kernel_size, (3, 3))
        self.assertEqual(model.embedding.context.kernel_size, (5, 5))

        for height, width in ((8, 10), (9, 7)):
            uv = torch.rand(2, 2, height, width)
            output = model(uv, reference_indices=torch.tensor([[0, 1], [2, 3]]))
            self.assertEqual(tuple(output["uv_embedding"].shape),
                             (2, 8, height, width))
            self.assertEqual(tuple(output["relation_logits"].shape),
                             (2, height, width, 2))


if __name__ == "__main__":
    unittest.main()
