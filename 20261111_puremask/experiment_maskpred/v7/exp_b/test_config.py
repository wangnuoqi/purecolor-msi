import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
V6_CONFIG = ROOT.parents[1] / "v6/exp_b/config_exp_b.json"
V7_CONFIG = ROOT / "config_exp_b.json"


class ExperimentConfigTest(unittest.TestCase):
    def test_training_protocol_matches_v6_and_writes_under_v7(self):
        v6 = json.loads(V6_CONFIG.read_text())
        v7 = json.loads(V7_CONFIG.read_text())
        for key, value in v6.items():
            if key not in {"architecture", "output_dir"}:
                self.assertEqual(v7[key], value, key)
        self.assertEqual(v7["architecture"], "v7_b_uv_multiscale_1_3_5_v1")
        self.assertEqual(v7["output_dir"], "runs/exp-b-5x5-parallel")
        self.assertTrue((V7_CONFIG.parent / v7["train_csv"]).resolve().is_file())


if __name__ == "__main__":
    unittest.main()
