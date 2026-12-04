import json
import unittest
from pathlib import Path


class ExpEConfigTest(unittest.TestCase):
    def test_selected_frozen_branch_checkpoints_and_inputs_exist(self):
        root = Path(__file__).resolve().parent
        config = json.loads((root / "config_exp_e.json").read_text())
        self.assertEqual(config["architecture"],
                         "v7_e_v6b_v7c_frozen_learned_gate_v1")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertEqual(config["workers"], 8)
        for key in ("initial_v6_b_checkpoint", "initial_v7_c_checkpoint",
                    "train_csv", "filtered_image_dir"):
            self.assertTrue((root / config[key]).resolve().exists(), key)


if __name__ == "__main__":
    unittest.main()
