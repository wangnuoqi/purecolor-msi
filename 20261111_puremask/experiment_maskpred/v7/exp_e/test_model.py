import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


class FrozenGateRelationTest(unittest.TestCase):
    def test_frozen_branches_feed_normalized_learned_gate(self):
        from exp_e.model import ARCHITECTURE, FrozenGateRelation

        model = FrozenGateRelation(embedding_dim=8, hidden=32)
        raw = torch.rand(2, 2, 7, 9)
        bilateral = torch.rand(2, 2, 7, 9)
        refs = torch.tensor([[0, 1], [2, 3]])
        result = model((raw, bilateral), refs)

        self.assertEqual(ARCHITECTURE, "v7_e_v6b_v7c_frozen_learned_gate_v1")
        self.assertEqual(tuple(result["fused_relation_logits"].shape), (2, 7, 9, 2))
        self.assertEqual(tuple(result["gate_weights"].shape), (2, 7, 9, 2, 2))
        torch.testing.assert_close(result["gate_weights"].sum(dim=-1),
                                   torch.ones(2, 7, 9, 2))

    def test_backward_updates_only_gate(self):
        from exp_e.model import FrozenGateRelation

        model = FrozenGateRelation(embedding_dim=8, hidden=32)
        raw = torch.rand(1, 2, 6, 8)
        bilateral = torch.rand(1, 2, 6, 8)
        refs = torch.tensor([[0, 8]])
        model((raw, bilateral), refs)["fused_relation_logits"].sum().backward()

        self.assertTrue(all(parameter.grad is None
                            for parameter in model.b_branch.parameters()))
        self.assertTrue(all(parameter.grad is None
                            for parameter in model.c_branch.parameters()))
        self.assertTrue(any(parameter.grad is not None
                            for parameter in model.gate.parameters()))


if __name__ == "__main__":
    unittest.main()
