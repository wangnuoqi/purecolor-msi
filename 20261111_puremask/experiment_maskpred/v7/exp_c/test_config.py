import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
V7_B_CONFIG = ROOT.parent / "exp_b/config_exp_b.json"
V7_C_CONFIG = ROOT / "config_exp_c.json"


class ExperimentConfigTest(unittest.TestCase):
    def test_training_protocol_matches_v7_b_and_uses_filtered_manifest(self):
        b = json.loads(V7_B_CONFIG.read_text())
        c = json.loads(V7_C_CONFIG.read_text())
        changed = {"experiment", "architecture", "output_dir", "train_csv",
                   "source_manifest", "filtered_image_dir"}
        for key, value in b.items():
            if key not in changed:
                self.assertEqual(c[key], value, key)
        self.assertEqual(c["architecture"], "v7_c_uv_1x1_bilateral_v1")
        self.assertEqual(c["output_dir"], "runs/exp-c-1x1-bilateral")
        self.assertEqual(c["image_column"], "image_norm_srgb")
        self.assertEqual(c["workers"], 8)
        self.assertTrue((ROOT / c["filtered_image_dir"] / "addv6_000001.png").resolve().is_file())
        self.assertTrue((ROOT / c["source_manifest"]).resolve().is_file())


if __name__ == "__main__":
    unittest.main()
