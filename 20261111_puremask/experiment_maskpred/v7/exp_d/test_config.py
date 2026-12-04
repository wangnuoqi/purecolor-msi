import json
import unittest
from pathlib import Path


class ExpDConfigTest(unittest.TestCase):
    def test_uses_selected_pretrained_checkpoints_and_dual_input_data(self):
        root = Path(__file__).resolve().parent
        config = json.loads((root / "config_exp_d.json").read_text())
        self.assertEqual(config["architecture"],
                         "v7_d_v6b_v7c_learned_relation_fusion_v1")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertTrue((root / config["initial_v6_b_checkpoint"]).resolve().is_file())
        self.assertTrue((root / config["initial_v7_c_checkpoint"]).resolve().is_file())
        self.assertTrue((root / config["filtered_image_dir"]).resolve().is_dir())
        self.assertEqual(config["workers"], 8)


if __name__ == "__main__":
    unittest.main()
