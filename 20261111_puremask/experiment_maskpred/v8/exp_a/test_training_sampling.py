from pathlib import Path
import sys
import unittest

import torch
import json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


class TrainingReferenceFeatureTest(unittest.TestCase):
    def test_shared_trainer_rejects_single_pixel_sampling_config(self):
        from common.train import validate_config, validate_resume_sampling

        config_path = ROOT.parent / "exp_c/config_exp_c_c.json"
        config = json.loads(config_path.read_text())
        config["sampling"] = "one_pixel_per_instance_id"

        with self.assertRaisesRegex(ValueError, "instance_centroid_3x3_mean"):
            validate_config(config, "c")

        with self.assertRaisesRegex(ValueError, "sampling differs"):
            validate_resume_sampling({"reference_sampling": "one_pixel_per_instance_id"})

    def test_shared_training_path_uses_mean_rgb_references_for_branch_and_gate(self):
        from common.model import FrozenGateRelation, UVRelation
        from common.train import relation_outputs

        torch.manual_seed(17)
        batch = {
            "rgb": torch.rand(1, 3, 3, 4),
            "rgb_bilateral": torch.rand(1, 3, 3, 4),
        }
        references = torch.tensor([[0, 5]])
        valid = torch.tensor([[True, True]])
        first_means = (torch.tensor([[[0.2, 0.2, 0.2], [0.7, 0.5, 0.3]]]),
                       torch.tensor([[[0.3, 0.2, 0.1], [0.8, 0.6, 0.4]]]))
        changed_means = (torch.tensor([[[0.9, 0.1, 0.2], [0.1, 0.9, 0.3]]]),
                         torch.tensor([[[0.1, 0.8, 0.2], [0.2, 0.1, 0.9]]]))
        config = {"amp": False}
        branch = UVRelation().eval()
        gate = FrozenGateRelation().eval()

        branch_first = relation_outputs(
            branch, batch, torch.device("cpu"), config, references, valid, "c",
            first_means)
        branch_changed = relation_outputs(
            branch, batch, torch.device("cpu"), config, references, valid, "c",
            changed_means)
        gate_first = relation_outputs(
            gate, batch, torch.device("cpu"), config, references, valid, None,
            first_means)
        gate_changed = relation_outputs(
            gate, batch, torch.device("cpu"), config, references, valid, None,
            changed_means)

        self.assertEqual(set(branch_first), {"c"})
        self.assertEqual(tuple(branch_first["c"].shape), (1, 3, 4, 2))
        self.assertFalse(torch.equal(branch_first["c"], branch_changed["c"]))
        self.assertFalse(torch.equal(gate_first["fused"], gate_changed["fused"]))


if __name__ == "__main__":
    unittest.main()
