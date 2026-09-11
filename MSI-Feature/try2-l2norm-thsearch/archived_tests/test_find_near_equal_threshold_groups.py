import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/find_near_equal_threshold_groups.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("find_near_equal_threshold_groups", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FindNearEqualThresholdGroupsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_find_groups_requires_total_span_within_tolerance(self):
        threshold_by_combo = {
            "123": 0.1000,
            "124": 0.1030,
            "125": 0.1045,
            "126": 0.1100,
        }
        rows = self.mod.find_near_equal_groups(threshold_by_combo, tolerance=0.005, min_group_size=3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["combo_tokens"], ["123", "124", "125"])
        self.assertEqual(rows[0]["combo_channels"], [[1, 2, 3], [1, 2, 4], [1, 2, 5]])
        self.assertAlmostEqual(rows[0]["threshold_span"], 0.0045, places=7)

    def test_find_groups_returns_maximal_windows_only(self):
        threshold_by_combo = {
            "123": 0.2000,
            "124": 0.2010,
            "125": 0.2020,
            "126": 0.2030,
            "127": 0.2095,
        }
        rows = self.mod.find_near_equal_groups(threshold_by_combo, tolerance=0.005, min_group_size=3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["combo_tokens"], ["123", "124", "125", "126"])


if __name__ == "__main__":
    unittest.main()
