import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/analyze_fixed_threshold_groups.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("analyze_fixed_threshold_groups", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AnalyzeFixedThresholdGroupsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_dense_threshold_groups_finds_dense_bins_and_merges_neighbors(self):
        threshold_by_combo = {
            "123": 0.11,
            "124": 0.12,
            "125": 0.19,
            "126": 0.21,
            "127": 0.52,
            "128": 0.53,
            "129": 0.55,
        }
        groups = self.mod.dense_threshold_groups(threshold_by_combo, bin_width=0.1, min_combo_count=2)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["combo_count"], 4)
        self.assertEqual(groups[0]["combo_tokens"], ["123", "124", "125", "126"])
        self.assertTrue(np.isclose(groups[0]["pure_threshold_median"], 0.155))
        self.assertEqual(groups[1]["combo_tokens"], ["127", "128", "129"])

    def test_evaluate_group_on_datasets_reports_mix_percentile(self):
        group = {
            "combo_tokens": ["123", "124"],
            "pure_threshold_median": 0.5,
        }
        pure_metric_map = {
            "123": np.asarray([0.1, 0.3, 0.7], dtype=np.float64),
            "124": np.asarray([0.2, 0.4, 0.8], dtype=np.float64),
        }
        mix_metric_map = {
            "123": np.asarray([0.2, 0.6, 0.9], dtype=np.float64),
            "124": np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        }
        out = self.mod.evaluate_group_on_datasets(group, pure_metric_map=pure_metric_map, mix_metric_map=mix_metric_map)
        per_combo = {row["combo_token"]: row for row in out["per_combo"]}
        self.assertTrue(np.isclose(per_combo["123"]["pure_keep_rate"], 2.0 / 3.0))
        self.assertTrue(np.isclose(per_combo["123"]["mix_percentile_of_threshold"], 100.0 / 3.0))
        self.assertTrue(np.isclose(per_combo["124"]["mix_percentile_of_threshold"], 100.0))


if __name__ == "__main__":
    unittest.main()
