import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/combo_stage_pipeline.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("combo_stage_pipeline", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ComboStagePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_extract_combo_specs_for_group_size_uses_threshold_values(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 70.0,
                    "size_rows": [
                        {
                            "group_size": 3,
                            "selected_structure": {
                                "combo_tokens": ["278", "267", "236"],
                                "combo_channels": [[2, 7, 8], [2, 6, 7], [2, 3, 6]],
                                "threshold_values": [1.31, 1.32, 1.33],
                            },
                        }
                    ],
                }
            ]
        }

        specs = self.mod.extract_combo_specs_for_group_size(payload, percentile=70.0, group_size=3)

        self.assertEqual([spec.combo_token for spec in specs], ["278", "267", "236"])
        self.assertEqual([spec.combo for spec in specs], [(2, 7, 8), (2, 6, 7), (2, 3, 6)])
        self.assertTrue(np.allclose([spec.stage1_threshold for spec in specs], [1.31, 1.32, 1.33]))

    def test_run_combo_pipeline_keeps_selected_cluster_and_marks_pure(self):
        cube = np.zeros((4, 4, 9), dtype=np.float32)
        cube[0:2, 0:2, 0:3] = np.asarray(
            [
                [[1.00, 0.00, 0.00], [1.00, 0.00, 0.00]],
                [[1.00, 0.00, 0.00], [1.00, 0.00, 0.00]],
            ],
            dtype=np.float32,
        )
        cube[0:2, 2:4, 0:3] = np.asarray(
            [
                [[0.98, 0.01, 0.01], [0.99, 0.00, 0.01]],
                [[0.97, 0.02, 0.01], [0.98, 0.01, 0.01]],
            ],
            dtype=np.float32,
        )
        cube[2:4, 0:2, 0:3] = np.asarray(
            [
                [[1.00, 0.00, 0.00], [0.00, 1.00, 0.00]],
                [[0.00, 0.00, 1.00], [0.60, 0.20, 0.20]],
            ],
            dtype=np.float32,
        )
        cube[2:4, 2:4, 0:3] = np.asarray(
            [
                [[0.00, 1.00, 0.00], [0.00, 0.00, 1.00]],
                [[1.00, 0.00, 0.00], [0.20, 0.60, 0.20]],
            ],
            dtype=np.float32,
        )

        combo_spec = self.mod.ComboSpec(combo=(1, 2, 3), stage1_threshold=15.0)
        stage1_cfg = self.mod.Stage1Config(win_h=2, win_w=2, stride_h=2, stride_w=2)
        stage2_cfg = self.mod.Stage2Config(
            dbscan_eps=0.05,
            dbscan_min_samples=2,
            image_pure_area_threshold=0.20,
            coord_mode="sum_ratio",
        )

        result = self.mod.run_combo_pipeline(
            cube=cube,
            combo_spec=combo_spec,
            stage1_config=stage1_cfg,
            stage2_config=stage2_cfg,
        )

        self.assertEqual(result.stage1.selected_patch_ids, [0, 1])
        self.assertEqual(result.stage2.clustered_patch_ids, [0, 1])
        self.assertEqual(result.stage2.pred_label, "pure")
        self.assertAlmostEqual(result.stage2.pure_area_ratio, 0.5, places=7)

    def test_load_combo_specs_from_json_file(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 80.0,
                    "size_rows": [
                        {
                            "group_size": 2,
                            "selected_structure": {
                                "combo_tokens": ["158", "156"],
                                "combo_channels": [[1, 5, 8], [1, 5, 6]],
                                "threshold_values": [0.63, 0.64],
                            },
                        }
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "selection.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            specs = self.mod.load_combo_specs_from_selection_json(
                selection_json=path,
                percentile=80.0,
                group_size=2,
            )

        self.assertEqual([spec.combo_token for spec in specs], ["158", "156"])


if __name__ == "__main__":
    unittest.main()
