import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/plot_pure_percentiles_p50_p90.py")


def load_module():
    spec = importlib.util.spec_from_file_location("plot_pure_percentiles_p50_p90", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlotPurePercentilesP50P90Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_default_percentiles_is_p80_only(self):
        self.assertEqual(self.mod.DEFAULT_PERCENTILES, (80.0,))

    def test_palette_uses_saturated_non_green_colors(self):
        palette = list(self.mod.PALETTE)
        self.assertEqual(len(palette), 6)
        self.assertNotIn("#2E8B57", palette)
        self.assertNotIn("#7A7A7A", palette)

    def test_find_target_threshold_groups_filters_size3_and_tolerance(self):
        threshold_by_combo = {
            "123": 0.1000,
            "124": 0.1030,
            "125": 0.1045,
            "126": 0.1120,
            "127": 0.1130,
            "128": 0.1140,
        }
        groups = self.mod.find_target_threshold_groups(
            threshold_by_combo=threshold_by_combo,
            tolerance=0.005,
            target_group_size=3,
        )
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["combo_tokens"], ["126", "127", "128"])
        self.assertLessEqual(groups[0]["threshold_span"], 0.005)

    def test_plot_percentile_ranks_writes_svg_with_group_annotations(self):
        ranked_line = {
            "combo_tokens": ["111", "222", "333", "444"],
            "values": np.asarray([0.10, 0.20, 0.30, 0.40], dtype=np.float64),
        }
        threshold_groups = [
            {
                "combo_tokens": ["222", "333", "444"],
                "threshold_span": 0.004,
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "demo_pure_p50_p90"
            self.mod.plot_percentile_ranks(
                ranked_line=ranked_line,
                out_path=out_path,
                percentile=80.0,
                threshold_groups=threshold_groups,
            )
            svg_path = out_path.with_suffix(".svg")
            self.assertTrue(svg_path.exists())
            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertIn("<text", svg_text)
            self.assertIn("Pure combo threshold ranks", svg_text)
            self.assertIn("222-333-444", svg_text)
            self.assertIn("font-size: 16px", svg_text)


if __name__ == "__main__":
    unittest.main()
