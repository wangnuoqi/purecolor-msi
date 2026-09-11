import importlib.util
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/select_min_mean_mix_percentile_structures.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("select_min_mean_mix_percentile_structures", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SelectMinMeanMixPercentileStructuresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_selects_structure_with_smallest_mean_mix_percentile_per_size(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 70.0,
                    "structures": [
                        {
                            "group_size": 3,
                            "combo_tokens": ["123", "124", "125"],
                            "threshold_span": 0.020,
                            "per_combo": [
                                {"mix_percentile_of_threshold": 20.0},
                                {"mix_percentile_of_threshold": 25.0},
                                {"mix_percentile_of_threshold": 35.0},
                            ],
                        },
                        {
                            "group_size": 3,
                            "combo_tokens": ["234", "235", "236"],
                            "threshold_span": 0.030,
                            "per_combo": [
                                {"mix_percentile_of_threshold": 10.0},
                                {"mix_percentile_of_threshold": 15.0},
                                {"mix_percentile_of_threshold": 20.0},
                            ],
                        },
                        {
                            "group_size": 4,
                            "combo_tokens": ["345", "346", "347", "348"],
                            "threshold_span": 0.010,
                            "per_combo": [
                                {"mix_percentile_of_threshold": 18.0},
                                {"mix_percentile_of_threshold": 22.0},
                                {"mix_percentile_of_threshold": 24.0},
                                {"mix_percentile_of_threshold": 26.0},
                            ],
                        },
                    ],
                }
            ]
        }

        rows = self.mod.select_min_mean_mix_percentile_structures(payload)
        size_rows = {row["group_size"]: row for row in rows[0]["size_rows"]}

        self.assertEqual(size_rows[3]["selected_structure"]["combo_tokens"], ["234", "235", "236"])
        self.assertAlmostEqual(size_rows[3]["selected_structure"]["mean_mix_percentile"], 15.0)
        self.assertEqual(size_rows[4]["selected_structure"]["combo_tokens"], ["345", "346", "347", "348"])
        self.assertAlmostEqual(size_rows[4]["selected_structure"]["mean_mix_percentile"], 22.5)

    def test_breaks_ties_by_threshold_span_then_combo_token(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 80.0,
                    "structures": [
                        {
                            "group_size": 2,
                            "combo_tokens": ["345", "346"],
                            "threshold_span": 0.020,
                            "per_combo": [
                                {"mix_percentile_of_threshold": 10.0},
                                {"mix_percentile_of_threshold": 20.0},
                            ],
                        },
                        {
                            "group_size": 2,
                            "combo_tokens": ["123", "124"],
                            "threshold_span": 0.010,
                            "per_combo": [
                                {"mix_percentile_of_threshold": 12.0},
                                {"mix_percentile_of_threshold": 18.0},
                            ],
                        },
                    ],
                }
            ]
        }

        rows = self.mod.select_min_mean_mix_percentile_structures(payload)
        selected = rows[0]["size_rows"][0]["selected_structure"]
        self.assertEqual(selected["combo_tokens"], ["123", "124"])
        self.assertAlmostEqual(selected["mean_mix_percentile"], 15.0)

    def test_run_analysis_writes_output_file(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 70.0,
                    "structures": [
                        {
                            "group_size": 2,
                            "combo_tokens": ["123", "124"],
                            "threshold_span": 0.010,
                            "per_combo": [
                                {"mix_percentile_of_threshold": 10.0},
                                {"mix_percentile_of_threshold": 14.0},
                            ],
                        }
                    ],
                }
            ]
        }
        input_path = Path("/fake/input.json")
        output_dir = Path("/fake/out")

        with (
            mock.patch.object(Path, "read_text", return_value=__import__("json").dumps(payload)),
            mock.patch.object(Path, "mkdir"),
            mock.patch.object(Path, "write_text") as mock_write_text,
        ):
            out_path = self.mod.run_analysis(input_path, output_dir)
            self.assertEqual(out_path.name, "min_mean_mix_percentile_selection.json")
            mock_write_text.assert_called_once()


if __name__ == "__main__":
    unittest.main()
