import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


class ExpEInferenceTest(unittest.TestCase):
    def test_frozen_gate_inference_returns_all_group_maps(self):
        from exp_e.infer_exp_e import infer_groups
        from exp_e.model import FrozenGateRelation

        model = FrozenGateRelation().eval()
        raw = np.random.default_rng(3).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        bilateral = np.random.default_rng(4).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        groups = infer_groups(model, raw, bilateral, torch.device("cpu"), 16, .5)
        self.assertEqual(set(groups), {"b", "c", "fused"})
        self.assertTrue(all(value.shape == (8, 9) for value in groups.values()))


if __name__ == "__main__":
    unittest.main()
