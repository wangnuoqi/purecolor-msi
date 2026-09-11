import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/select_min_mix_gap_structures.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("select_min_mix_gap_structures", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SelectMinMixGapStructuresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_selects_min_gap_structure_per_percentile_and_size(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 60.0,
                    "structures": [
                        {
                            "group_size": 2,
                            "combo_tokens": ["123", "124"],
                            "combo_channels": [[1, 2, 3], [1, 2, 4]],
                            "threshold_values": [0.1, 0.2],
                            "per_combo": [
                                {"mix_percentile_of_threshold": 20.0},
                                {"mix_percentile_of_threshold": 30.0},
                            ],
                        },
                        {
                            "group_size": 2,
                            "combo_tokens": ["125", "126"],
                            "combo_channels": [[1, 2, 5], [1, 2, 6]],
                            "threshold_values": [0.3, 0.31],
                            "per_combo": [
                                {"mix_percentile_of_threshold": 10.0},
                                {"mix_percentile_of_threshold": 12.0},
                            ],
                        },
                        {
                            "group_size": 3,
                            "combo_tokens": ["127", "128", "129"],
                            "combo_channels": [[1, 2, 7], [1, 2, 8], [1, 2, 9]],
                            "threshold_values": [0.4, 0.41, 0.45],
                            "per_combo": [
                                {"mix_percentile_of_threshold": 40.0},
                                {"mix_percentile_of_threshold": 41.0},
                                {"mix_percentile_of_threshold": 46.0},
                            ],
                        },
                        {
                            "group_size": 3,
                            "combo_tokens": ["130", "131", "132"],
                            "combo_channels": [[1, 3, 0], [1, 3, 1], [1, 3, 2]],
                            "threshold_values": [0.5, 0.51, 0.53],
                            "per_combo": [
                                {"mix_percentile_of_threshold": 35.0},
                                {"mix_percentile_of_threshold": 36.0},
                                {"mix_percentile_of_threshold": 36.5},
                            ],
                        },
                    ],
                }
            ]
        }
        rows = self.mod.select_min_gap_structures(payload)
        self.assertEqual(len(rows), 1)
        size_rows = {row["group_size"]: row for row in rows[0]["size_rows"]}
        self.assertEqual(size_rows[2]["selected_structure"]["combo_tokens"], ["125", "126"])
        self.assertEqual(size_rows[3]["selected_structure"]["combo_tokens"], ["130", "131", "132"])
        self.assertEqual(size_rows[2]["selected_structure"]["mix_gap"], 2.0)

    def test_run_analysis_writes_json(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 60.0,
                    "structures": [
                        {
                            "group_size": 2,
                            "combo_tokens": ["123", "124"],
                            "combo_channels": [[1, 2, 3], [1, 2, 4]],
                            "threshold_values": [0.1, 0.2],
                            "per_combo": [
                                {"mix_percentile_of_threshold": 20.0},
                                {"mix_percentile_of_threshold": 30.0},
                            ],
                        }
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "input.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            out_dir = tmp / "out"
            self.mod.run_analysis(in_path, out_dir)
            self.assertTrue((out_dir / "min_mix_gap_selection.json").exists())


if __name__ == "__main__":
    unittest.main()
