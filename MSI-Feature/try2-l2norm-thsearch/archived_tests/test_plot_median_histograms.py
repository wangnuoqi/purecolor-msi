import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/plot_median_histograms.py")


def load_module():
    spec = importlib.util.spec_from_file_location("plot_median_histograms", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlotMedianHistogramsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_normalized_histogram_sums_to_one(self):
        values = np.asarray([0.1, 0.2, 0.2, 0.8], dtype=np.float64)
        bins = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
        hist = self.mod.normalized_histogram(values, bins)
        self.assertTrue(np.allclose(hist, np.asarray([0.75, 0.25], dtype=np.float64)))
        self.assertTrue(np.isclose(np.sum(hist), 1.0))

    def test_histogram_quantile_summary_uses_binwise_quantiles(self):
        histograms = {
            "123": np.asarray([0.2, 0.8], dtype=np.float64),
            "124": np.asarray([0.4, 0.6], dtype=np.float64),
            "125": np.asarray([0.8, 0.2], dtype=np.float64),
        }
        summary = self.mod.histogram_quantile_summary(histograms)
        self.assertTrue(np.allclose(summary["median"], np.asarray([0.4, 0.6], dtype=np.float64)))
        self.assertTrue(np.allclose(summary["q25"], np.asarray([0.3, 0.4], dtype=np.float64)))
        self.assertTrue(np.allclose(summary["q75"], np.asarray([0.6, 0.7], dtype=np.float64)))

    def test_aggregate_histogram_merges_values_before_binning(self):
        metric_map = {
            "123": np.asarray([0.1, 0.2], dtype=np.float64),
            "124": np.asarray([0.7, 0.9], dtype=np.float64),
        }
        bins = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
        hist = self.mod.aggregate_histogram(metric_map, bins)
        self.assertTrue(np.allclose(hist, np.asarray([0.5, 0.5], dtype=np.float64)))


if __name__ == "__main__":
    unittest.main()
