import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
V8_ROOT = ROOT.parent
sys.path.insert(0, str(V8_ROOT))


class ExpDConfigTest(unittest.TestCase):
    def test_exp_d_gate_uses_its_branch_inputs_and_best_checkpoint_paths(self):
        import hashlib
        import torch
        from common.model import load_branch_checkpoints
        from common.train import validate_config

        config_path = ROOT / "config_exp_d_gate.json"
        config = json.loads(config_path.read_text())
        validate_config(config, None)
        for branch, input_key in (("b", "image_dir"), ("c", "filtered_image_dir")):
            with self.subTest(branch=branch):
                branch_config = json.loads((ROOT / f"config_exp_d_{branch}.json").read_text())
                self.assertEqual(config[input_key], branch_config["image_dir"])
                self.assertEqual(config["image_column"], branch_config["image_column"])
                self.assertEqual(config[f"initial_{branch}_checkpoint"],
                                 f'{branch_config["output_dir"]}/best.pt')
        self.assertEqual(config["sampling"], "instance_centroid_3x3_mean")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertTrue(config["image_dir"].endswith("images_norm_srgb"))
        self.assertTrue(config["filtered_image_dir"].endswith(
            "images_norm_srgb_mean3x3_filtered"))
        self.assertEqual(config["output_dir"], "runs/exp-d-gate-center3x3")

        gate_path = ROOT / config["output_dir"] / "best.pt"
        gate = torch.load(gate_path, map_location="cpu", weights_only=False)
        self.assertEqual(gate["experiment"], "exp-d-gate")
        b_path = ROOT / config["initial_b_checkpoint"]
        c_path = ROOT / config["initial_c_checkpoint"]
        b_checkpoint, c_checkpoint = load_branch_checkpoints(
            b_path, c_path, retrained=True)
        self.assertEqual(gate["b_checkpoint_sha256"],
                         hashlib.sha256(b_path.read_bytes()).hexdigest())
        self.assertEqual(gate["c_checkpoint_sha256"],
                         hashlib.sha256(c_path.read_bytes()).hexdigest())

    def test_exp_d_b_branch_uses_v1_addv8_norm_srgb(self):
        from common.train import validate_config

        config = json.loads((ROOT / "config_exp_d_b.json").read_text())
        validate_config(config, "b")
        self.assertEqual(config["experiment"], "exp-d-b")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertEqual(config["image_dir"],
                         "../../../data/v1_addv8/generated_full/images_norm_srgb")
        self.assertEqual(config["sampling"], "instance_centroid_3x3_mean")
        self.assertEqual(config["output_dir"], "runs/exp-d-b-center3x3")

    def test_exp_d_c_branch_uses_v1_addv8_mean3x3_norm_srgb(self):
        from common.train import validate_config

        config = json.loads((ROOT / "config_exp_d_c.json").read_text())
        validate_config(config, "c")
        self.assertEqual(config["experiment"], "exp-d-c")
        self.assertEqual(config["image_column"], "image_norm_srgb")
        self.assertEqual(config["image_dir"],
                         "../../../data/v1_addv8/generated_full/images_norm_srgb_mean3x3_filtered")
        self.assertEqual(config["sampling"], "instance_centroid_3x3_mean")
        self.assertEqual(config["output_dir"], "runs/exp-d-c-center3x3")

    def test_exp_d_has_its_own_shared_core_training_entry(self):
        entry = ROOT / "train_exp_d.py"
        self.assertTrue(entry.is_file())
        modules = set()
        for node in ast.walk(ast.parse(entry.read_text())):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module)
        self.assertIn("common.train", modules)
        self.assertFalse(any(name and ("exp_a" in name or "exp_c" in name)
                             for name in modules))


if __name__ == "__main__":
    unittest.main()
