import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parent
V8_ROOT = ROOT.parent
sys.path.insert(0, str(V8_ROOT))


class ExpCStandaloneConfigTest(unittest.TestCase):
    def test_exp_c_b_branch_uses_v1_addv8_grayworld_input(self):
        from common.train import validate_config

        config = json.loads((ROOT / "config_exp_c_b.json").read_text())
        validate_config(config, "b")
        self.assertEqual(config["experiment"], "exp-c-b")
        self.assertEqual(config["train_csv"],
                         "../../../data/v1_addv8/generated_full/manifest.csv")
        self.assertEqual(config["image_dir"],
                         "../../../data/v1_addv8/generated_full/images_grayworld_norm_srgb")
        self.assertEqual(config["output_dir"], "runs/exp-c-b-grayworld-center3x3")
        self.assertEqual(config["sampling"], "instance_centroid_3x3_mean")

    def test_exp_c_has_standalone_trainer_and_c_branch_config(self):
        from common.train import validate_config

        entry = ROOT / "train_exp_c.py"
        self.assertTrue(entry.is_file())
        imported_modules = set()
        for node in ast.walk(ast.parse(entry.read_text())):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported_modules.add(node.module)
        self.assertIn("common.train", imported_modules)
        self.assertFalse(any("exp_a" in name for name in imported_modules))

        config = json.loads((ROOT / "config_exp_c_c.json").read_text())
        validate_config(config, "c")
        self.assertEqual(config["experiment"], "exp-c-c")
        self.assertEqual(config["train_csv"],
                         "../../../data/v1_addv8/generated_full/manifest.csv")
        self.assertEqual(config["sampling"], "instance_centroid_3x3_mean")
        self.assertEqual(config["image_dir"],
                         "../../../data/v1_addv8/generated_full/images_grayworld_norm_srgb_mean3x3_filtered")
        self.assertEqual(config["output_dir"], "runs/exp-c-c-grayworld-mean3x3-center3x3")

    def test_exp_c_gate_uses_exp_c_b_and_c_checkpoints(self):
        from common.train import validate_config
        from common.model import load_branch_checkpoints

        config = json.loads((ROOT / "config_exp_c_gate.json").read_text())
        validate_config(config, None)
        b_source = torch.load(V8_ROOT / "exp_a/runs/exp-a-b/best.pt",
                              map_location="cpu", weights_only=False)
        b_source["experiment"] = "exp-c-b"
        with tempfile.TemporaryDirectory() as temporary:
            b_path = Path(temporary) / "exp-c-b.pt"
            torch.save(b_source, b_path)
            b_checkpoint, c_checkpoint = load_branch_checkpoints(
                b_path, V8_ROOT / "exp_b/runs/exp-c-c/best.pt", retrained=True)
        self.assertEqual(b_checkpoint["experiment"], "exp-c-b")
        self.assertEqual(c_checkpoint["experiment"], "exp-c-c")
        self.assertEqual(config["experiment"], "exp-c-gate")
        self.assertEqual(config["train_csv"],
                         "../../../data/v1_addv8/generated_full/manifest.csv")
        self.assertEqual(config["sampling"], "instance_centroid_3x3_mean")
        self.assertEqual(config["initial_b_checkpoint"],
                         "runs/exp-c-b-grayworld-center3x3/best.pt")
        self.assertEqual(config["initial_c_checkpoint"],
                         "runs/exp-c-c-grayworld-mean3x3-center3x3/best.pt")
        self.assertEqual(config["image_dir"],
                         "../../../data/v1_addv8/generated_full/images_grayworld_norm_srgb")
        self.assertEqual(config["filtered_image_dir"],
                         "../../../data/v1_addv8/generated_full/images_grayworld_norm_srgb_mean3x3_filtered")
        self.assertEqual(config["output_dir"],
                         "runs/exp-c-gate-grayworld-mean3x3-center3x3")


if __name__ == "__main__":
    unittest.main()
