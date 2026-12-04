import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exp_a"))


class ExpBCBranchConfigTest(unittest.TestCase):
    def test_c_branch_uses_the_requested_bilateral_input(self):
        from train_exp_a import BRANCHES, validate_config

        config = json.loads((ROOT / "config_exp_b_c.json").read_text())
        self.assertIn("c", BRANCHES)
        validate_config(config, "c")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertTrue(config["image_dir"].endswith(
            "images_norm_srgb_bilateral_filtered"))
        self.assertEqual(config["output_dir"], "runs/exp-b-c-center3x3")


if __name__ == "__main__":
    unittest.main()
