import importlib.util
import sys
import unittest
from pathlib import Path


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/run_combo_stage_pipeline.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("run_combo_stage_pipeline", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RunComboStagePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_ensemble_rows_votes_on_final_stage2_labels(self):
        rows = [
            {"image_name": "a.npy", "image_path": "/tmp/a.npy", "dataset": "pure", "combo_token": "123", "pred_label_stage2": "pure"},
            {"image_name": "a.npy", "image_path": "/tmp/a.npy", "dataset": "pure", "combo_token": "456", "pred_label_stage2": "mix"},
            {"image_name": "a.npy", "image_path": "/tmp/a.npy", "dataset": "pure", "combo_token": "789", "pred_label_stage2": "pure"},
            {"image_name": "b.npy", "image_path": "/tmp/b.npy", "dataset": "mix", "combo_token": "123", "pred_label_stage2": "mix"},
            {"image_name": "b.npy", "image_path": "/tmp/b.npy", "dataset": "mix", "combo_token": "456", "pred_label_stage2": "mix"},
        ]

        out = self.mod._ensemble_rows(rows)

        self.assertEqual(len(out), 2)
        first = out[0]
        second = out[1]
        self.assertEqual(first["image_name"], "a.npy")
        self.assertEqual(first["pred_label_final"], "pure")
        self.assertEqual(first["pure_votes"], 2)
        self.assertEqual(first["mix_votes"], 1)
        self.assertEqual(second["image_name"], "b.npy")
        self.assertEqual(second["pred_label_final"], "mix")


if __name__ == "__main__":
    unittest.main()
