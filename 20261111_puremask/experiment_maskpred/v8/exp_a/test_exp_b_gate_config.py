import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class ExpBGateConfigTest(unittest.TestCase):
    def test_gate_config_pairs_exp_b_branch_inputs_and_selected_checkpoints(self):
        from train_exp_a import validate_config

        config_path = ROOT.parent / "exp_b/config_exp_b_gate.json"
        config = json.loads(config_path.read_text())
        validate_config(config, None)

        self.assertEqual(config["experiment"], "exp-b-gate")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertTrue(config["image_dir"].endswith("images_norm_srgb"))
        self.assertTrue(config["filtered_image_dir"].endswith(
            "images_norm_srgb_bilateral_filtered"))
        self.assertTrue((config_path.parent / config["initial_b_checkpoint"]).is_file())
        self.assertTrue((config_path.parent / config["initial_c_checkpoint"]).is_file())
        self.assertEqual(config["output_dir"], "runs/exp-b-gate-center3x3")

    def test_exp_c_gate_accepts_exp_a_b_and_exp_c_c_base_models(self):
        from train_exp_a import validate_config
        from model import load_branch_checkpoints

        config_path = ROOT.parent / "exp_c/config_exp_c_gate.json"
        config = json.loads(config_path.read_text())

        try:
            validate_config(config, None)
        except ValueError as error:
            self.fail(f"Exp-C gate config was rejected: {error}")

        b_source = torch.load(ROOT / "runs/exp-a-b/best.pt",
                              map_location="cpu", weights_only=False)
        b_source["experiment"] = "exp-c-b"
        with tempfile.TemporaryDirectory() as temporary:
            b_path = Path(temporary) / "exp-c-b.pt"
            torch.save(b_source, b_path)
            b_checkpoint, c_checkpoint = load_branch_checkpoints(
                b_path, ROOT.parent / "exp_b/runs/exp-c-c/best.pt",
                retrained=True)
        self.assertEqual(b_checkpoint["experiment"], "exp-c-b")
        self.assertEqual(c_checkpoint["experiment"], "exp-c-c")
        self.assertEqual(config["experiment"], "exp-c-gate")
        self.assertEqual(config["initial_b_checkpoint"],
                         "runs/exp-c-b-center3x3/best.pt")
        self.assertEqual(config["initial_c_checkpoint"],
                         "runs/exp-c-c-center3x3/best.pt")
        self.assertEqual(config["output_dir"], "runs/exp-c-gate-center3x3")


if __name__ == "__main__":
    unittest.main()
