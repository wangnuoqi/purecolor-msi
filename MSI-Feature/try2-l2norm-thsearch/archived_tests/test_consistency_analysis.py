import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-thsearch/consistency_analysis.py")


def load_module():
    spec = importlib.util.spec_from_file_location("consistency_analysis", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ConsistencyAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_intersection_ratio_per_image(self):
        selected = {
            "img1": {
                "123": {0, 1, 2},
                "124": {1, 2},
                "125": {1, 2, 3},
            }
        }
        patch_counts = {"img1": 4}
        result = self.mod.intersection_ratio_per_image(
            selected_sets=selected,
            combo_tokens=["123", "124", "125"],
            patch_counts=patch_counts,
        )
        self.assertEqual(result["per_image"]["img1"]["intersection_count"], 2)
        self.assertTrue(np.isclose(result["per_image"]["img1"]["intersection_ratio"], 0.5))

    def test_summarize_ratios(self):
        ratios = [0.1, 0.2, 0.4]
        summary = self.mod.summarize_ratios(ratios)
        self.assertEqual(summary["count"], 3)
        self.assertTrue(np.isclose(summary["mean"], 0.23333333333333334))
        self.assertTrue(np.isclose(summary["median"], 0.2))
        self.assertTrue(np.isclose(summary["min"], 0.1))
        self.assertTrue(np.isclose(summary["max"], 0.4))

    def test_threshold_map_from_rows_skips_invalid(self):
        rows = [
            {"combo_token": "123", "has_valid_threshold": True, "best_threshold": 1.2},
            {"combo_token": "124", "has_valid_threshold": False, "best_threshold": None},
            {"combo_token": "125", "has_valid_threshold": True, "best_threshold": 0.8},
        ]
        result = self.mod.threshold_map_from_rows(rows)
        self.assertEqual(result, {"123": 1.2, "125": 0.8})

    def test_consensus_patch_ids_supports_fraction_threshold(self):
        selected = {
            "123": {0, 1, 2, 4},
            "124": {1, 2, 3, 4},
            "125": {1, 2, 4},
            "126": {1, 4},
        }
        result = self.mod.consensus_patch_ids(selected, ["123", "124", "125", "126"], min_combo_fraction=0.75)
        self.assertEqual(result, {1, 2, 4})


if __name__ == "__main__":
    unittest.main()
