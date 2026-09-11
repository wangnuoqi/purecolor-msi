import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try4/search_sep_thresholds.py")


def load_module():
    spec = importlib.util.spec_from_file_location("search_sep_thresholds", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SearchSepThresholdsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_build_threshold_grid_includes_endpoints(self):
        grid = self.mod.build_threshold_grid(0.4, 3.0, 0.1)
        self.assertEqual(len(grid), 27)
        self.assertTrue(np.isclose(grid[0], 0.4))
        self.assertTrue(np.isclose(grid[-1], 3.0))

    def test_evaluate_combo_thresholds_uses_constraints_and_sep(self):
        grid = np.asarray([0.4, 0.8, 1.2, 1.6, 2.0], dtype=np.float64)
        pure = np.asarray([0.2, 0.5, 0.8, 1.2], dtype=np.float64)
        mix = np.asarray([0.3, 0.7, 1.8, 2.2], dtype=np.float64)

        result = self.mod.evaluate_combo_thresholds(
            combo_token="123",
            pure_metrics=pure,
            mix_metrics=mix,
            threshold_grid=grid,
            pure_min_rate=0.6,
            mix_max_rate=0.7,
        )

        self.assertTrue(result["has_valid_threshold"])
        self.assertTrue(np.isclose(result["best_threshold"], 1.6))
        self.assertTrue(np.isclose(result["best_sep"], 0.5))
        self.assertTrue(np.isclose(result["best_pure_rate"], 1.0))
        self.assertTrue(np.isclose(result["best_mix_rate"], 0.5))

    def test_select_top_fraction_keeps_top_third_by_sep(self):
        combo_rows = [
            {"combo_token": "123", "has_valid_threshold": True, "best_sep": 0.10, "best_mix_rate": 0.1, "best_pure_rate": 0.9, "best_threshold": 1.0},
            {"combo_token": "124", "has_valid_threshold": True, "best_sep": 0.40, "best_mix_rate": 0.2, "best_pure_rate": 0.8, "best_threshold": 1.1},
            {"combo_token": "125", "has_valid_threshold": False, "best_sep": None, "best_mix_rate": None, "best_pure_rate": None, "best_threshold": None},
            {"combo_token": "126", "has_valid_threshold": True, "best_sep": 0.30, "best_mix_rate": 0.3, "best_pure_rate": 0.7, "best_threshold": 1.2},
            {"combo_token": "127", "has_valid_threshold": True, "best_sep": 0.20, "best_mix_rate": 0.4, "best_pure_rate": 0.6, "best_threshold": 1.3},
            {"combo_token": "128", "has_valid_threshold": True, "best_sep": 0.50, "best_mix_rate": 0.1, "best_pure_rate": 0.95, "best_threshold": 1.4},
        ]

        selected = self.mod.select_top_fraction(combo_rows, numerator=1, denominator=3)
        selected_tokens = [row["combo_token"] for row in selected]
        self.assertEqual(selected_tokens, ["128", "124"])

    def test_plane_spread_metric_is_finite_when_projection_crosses_zero(self):
        pixels = np.asarray(
            [
                [1.0, 1.0, 1.0],
                [1.05, 0.95, 1.0],
                [0.95, 1.05, 1.0],
                [1.02, 0.98, 1.0],
            ],
            dtype=np.float64,
        )
        mod_metric = self.mod.load_metric_module()
        metric = self.mod.plane_spread_metric(mod_metric, pixels)
        self.assertTrue(np.isfinite(metric))
        self.assertGreaterEqual(metric, 0.0)


if __name__ == "__main__":
    unittest.main()
