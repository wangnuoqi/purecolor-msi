import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from exp_d.infer_exp_d import infer_groups
from exp_d.model import DualBranchRelation


class ExpDInferenceTest(unittest.TestCase):
    def test_inference_returns_two_branch_groups_and_learned_fusion_groups(self):
        model = DualBranchRelation().eval()
        raw = np.random.default_rng(1).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        bilateral = np.random.default_rng(2).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        groups = infer_groups(model, raw, bilateral, torch.device("cpu"), 16, .5)
        self.assertEqual(set(groups), {"b", "c", "fused"})
        self.assertTrue(all(value.shape == (8, 9) for value in groups.values()))


if __name__ == "__main__":
    unittest.main()
