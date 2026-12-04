import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


class DualBranchRelationTest(unittest.TestCase):
    def test_outputs_branch_relations_and_trainable_fused_relation(self):
        from exp_d.model import ARCHITECTURE, DualBranchRelation

        model = DualBranchRelation(embedding_dim=8, hidden=32).eval()
        raw = torch.rand(2, 2, 7, 9)
        filtered = torch.rand(2, 2, 7, 9)
        refs = torch.tensor([[0, 1], [2, 3]])
        output = model((raw, filtered), refs)

        self.assertEqual(ARCHITECTURE, "v7_d_v6b_v7c_learned_relation_fusion_v1")
        for key in ("b_relation_logits", "c_relation_logits", "fused_relation_logits"):
            self.assertEqual(tuple(output[key].shape), (2, 7, 9, 2))
        self.assertTrue(output["fused_relation_logits"].requires_grad)

    def test_loss_backpropagates_through_both_views_and_fusion_head(self):
        from exp_d.model import DualBranchRelation

        model = DualBranchRelation(embedding_dim=8, hidden=32)
        raw = torch.rand(1, 2, 6, 8)
        filtered = torch.rand(1, 2, 6, 8)
        refs = torch.tensor([[0, 8]])
        output = model((raw, filtered), refs)
        output["fused_relation_logits"].square().mean().backward()
        self.assertIsNotNone(model.b_branch.embedding.center[0].weight.grad)
        self.assertIsNotNone(model.c_branch.embedding[0].weight.grad)
        self.assertIsNotNone(model.fusion_embedding[0].weight.grad)
        self.assertIsNotNone(model.fusion_pair[-1].weight.grad)

    def test_bilateral_view_uses_same_deterministic_flips_as_raw_view(self):
        from train_exp_d import DualViewDataset
        import hashlib

        class FakeBase:
            augment = True
            seed = 7
            epoch = 3
            rows = [{"sample": "paired"}]

            def __len__(self):
                return 1

            def set_epoch(self, epoch):
                self.epoch = epoch

            def __getitem__(self, index):
                rgb = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
                digest = hashlib.sha256(
                    f"{self.seed}:{self.epoch}:paired".encode()).digest()
                if digest[0] & 1:
                    rgb = rgb[:, ::-1]
                if digest[1] & 1:
                    rgb = rgb[::-1]
                return {"rgb": torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255}

        with tempfile.TemporaryDirectory() as tmp:
            original = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
            Image.fromarray(original).save(Path(tmp) / "paired.png")
            sample = DualViewDataset(FakeBase(), Path(tmp))[0]
            torch.testing.assert_close(sample["rgb_bilateral"], sample["rgb"])


if __name__ == "__main__":
    unittest.main()
