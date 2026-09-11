import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/plot_stage1_combo_278_threshold_hist.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("plot_stage1_combo_278_threshold_hist", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlotStage1Combo278ThresholdHistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_combo_from_token_parses_channels(self):
        self.assertEqual(self.mod.combo_from_token("278"), (2, 7, 8))

    def test_compute_percentile_summary_reports_requested_quantiles(self):
        values = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        summary = self.mod.compute_percentile_summary(values, percentiles=(50.0, 90.0))
        self.assertEqual(set(summary.keys()), {"p50", "p90"})
        self.assertTrue(np.isclose(summary["p50"], 3.0))
        self.assertTrue(np.isclose(summary["p90"], 4.6))

    def test_plot_theta_histogram_writes_svg_with_percentile_labels(self):
        values = np.asarray([0.8, 0.9, 1.0, 1.1, 1.2, 1.3], dtype=np.float64)
        percentile_summary = self.mod.compute_percentile_summary(
            values,
            percentiles=(50.0, 60.0, 70.0, 80.0, 90.0),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "combo278_stage1_theta_hist.svg"
            self.mod.plot_theta_histogram(
                theta_values=values,
                percentile_summary=percentile_summary,
                combo_token="278",
                num_images=50,
                out_path=out_path,
            )
            self.assertTrue(out_path.exists())
            svg_text = out_path.read_text(encoding="utf-8")
            self.assertIn("combo 278 stage1 theta histogram", svg_text)
            self.assertIn("p50", svg_text)
            self.assertIn("p90", svg_text)


if __name__ == "__main__":
    unittest.main()
