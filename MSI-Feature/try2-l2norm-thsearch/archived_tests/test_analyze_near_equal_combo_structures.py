import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/analyze_near_equal_combo_structures.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("analyze_near_equal_combo_structures", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AnalyzeNearEqualComboStructuresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_enumerate_structures_returns_size_bounded_windows(self):
        threshold_by_combo = {
            "123": 0.1000,
            "124": 0.1020,
            "125": 0.1040,
            "126": 0.1065,
            "127": 0.1300,
        }
        rows = self.mod.enumerate_near_equal_structures(
            threshold_by_combo=threshold_by_combo,
            tolerance=0.005,
            min_group_size=2,
            max_group_size=4,
        )
        token_lists = [row["combo_tokens"] for row in rows]
        self.assertIn(["123", "124"], token_lists)
        self.assertIn(["124", "125"], token_lists)
        self.assertIn(["123", "124", "125"], token_lists)
        self.assertNotIn(["123", "124", "125", "126"], token_lists)

    def test_attach_mix_percentiles_reports_per_combo_mix_positions(self):
        structures = [
            {
                "group_size": 3,
                "combo_tokens": ["123", "124", "125"],
                "combo_channels": [[1, 2, 3], [1, 2, 4], [1, 2, 5]],
                "threshold_values": [0.10, 0.12, 0.13],
                "threshold_min": 0.10,
                "threshold_max": 0.13,
                "threshold_span": 0.03,
            }
        ]
        mix_metric_map = {
            "123": np.asarray([0.05, 0.10, 0.20], dtype=np.float64),
            "124": np.asarray([0.05, 0.10, 0.15, 0.20], dtype=np.float64),
            "125": np.asarray([0.12, 0.14, 0.16], dtype=np.float64),
        }
        out = self.mod.attach_mix_percentiles(structures, mix_metric_map)
        per_combo = out[0]["per_combo"]
        self.assertEqual(per_combo[0]["combo_token"], "123")
        self.assertEqual(per_combo[0]["combo_channels"], [1, 2, 3])
        self.assertTrue(np.isclose(per_combo[0]["mix_percentile_of_threshold"], 100.0 / 3.0))
        self.assertTrue(np.isclose(out[0]["mix_percentile_summary"]["median"], 33.33333333333333))


if __name__ == "__main__":
    unittest.main()
