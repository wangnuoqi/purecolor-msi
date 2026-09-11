import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/visualize_p70_size_selection.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("visualize_p70_size_selection", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class VisualizeP70SizeSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_extract_size_configs_for_percentile_uses_mean_threshold(self):
        payload = {
            "percentile_rows": [
                {
                    "percentile": 70.0,
                    "size_rows": [
                        {
                            "group_size": 2,
                            "selected_structure": {
                                "combo_tokens": ["248", "246"],
                                "combo_channels": [[2, 4, 8], [2, 4, 6]],
                                "threshold_values": [1.0, 1.2],
                            },
                        },
                        {
                            "group_size": 3,
                            "selected_structure": {
                                "combo_tokens": ["278", "267", "236"],
                                "combo_channels": [[2, 7, 8], [2, 6, 7], [2, 3, 6]],
                                "threshold_values": [1.3, 1.4, 1.6],
                            },
                        },
                        {
                            "group_size": 4,
                            "selected_structure": {
                                "combo_tokens": ["158", "156", "467", "457"],
                                "combo_channels": [[1, 5, 8], [1, 5, 6], [4, 6, 7], [4, 5, 7]],
                                "threshold_values": [0.6, 0.61, 0.62, 0.63],
                            },
                        },
                    ],
                }
            ]
        }
        rows = self.mod.extract_size_configs_for_percentile(payload, percentile=70.0)
        self.assertEqual([row["group_size"] for row in rows], [3, 4])
        self.assertAlmostEqual(rows[0]["mean_threshold"], (1.3 + 1.4 + 1.6) / 3.0, places=7)
        self.assertAlmostEqual(rows[0]["min_combo_fraction"], 2.0 / 3.0, places=7)
        self.assertAlmostEqual(rows[1]["min_combo_fraction"], 3.0 / 4.0, places=7)
        self.assertEqual(rows[1]["combo_channels"], [[1, 5, 8], [1, 5, 6], [4, 6, 7], [4, 5, 7]])

    def test_resolve_requested_paths_returns_matching_npy_files_in_requested_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first = root / "IMG20260114231907_1024x768_frameId_18880.npy"
            second = root / "IMG20260125064240_1024x768_frameId_388.npy"
            first.write_bytes(b"")
            second.write_bytes(b"")

            rows = self.mod.resolve_requested_paths(
                root,
                ["IMG20260125064240", "IMG20260114231907"],
            )

            self.assertEqual(rows, [second, first])


if __name__ == "__main__":
    unittest.main()
