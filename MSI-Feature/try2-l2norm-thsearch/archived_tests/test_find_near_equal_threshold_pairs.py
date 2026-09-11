import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/find_near_equal_threshold_pairs.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("find_near_equal_threshold_pairs", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FindNearEqualThresholdPairsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_find_near_equal_pairs_keeps_only_pairs_within_tolerance(self):
        threshold_by_combo = {
            "123": 0.1000,
            "124": 0.1030,
            "125": 0.1070,
            "126": 0.2000,
        }
        rows = self.mod.find_near_equal_pairs(threshold_by_combo, tolerance=0.005)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["combo_a"], "123")
        self.assertEqual(rows[0]["combo_b"], "124")
        self.assertEqual(rows[0]["combo_a_channels"], [1, 2, 3])
        self.assertEqual(rows[0]["combo_b_channels"], [1, 2, 4])
        self.assertAlmostEqual(rows[0]["threshold_gap"], 0.0030, places=7)
        self.assertEqual(rows[1]["combo_a"], "124")
        self.assertEqual(rows[1]["combo_b"], "125")

    def test_find_near_equal_pairs_sorts_by_gap_then_tokens(self):
        threshold_by_combo = {
            "127": 0.5000,
            "128": 0.5000,
            "129": 0.5040,
            "134": 0.5040,
        }
        rows = self.mod.find_near_equal_pairs(threshold_by_combo, tolerance=0.005)
        self.assertEqual(rows[0]["combo_a"], "127")
        self.assertEqual(rows[0]["combo_b"], "128")
        self.assertAlmostEqual(rows[0]["threshold_gap"], 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
