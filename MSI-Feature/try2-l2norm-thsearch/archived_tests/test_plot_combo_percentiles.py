import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/plot_combo_percentiles.py")


def load_module():
    spec = importlib.util.spec_from_file_location("plot_combo_percentiles", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlotComboPercentilesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_build_metric_matrix_stacks_rows_in_combo_order(self):
        metric_map = {
            "123": np.asarray([1.0, 2.0, 3.0], dtype=np.float64),
            "124": np.asarray([4.0, 5.0, 6.0], dtype=np.float64),
        }
        matrix = self.mod.build_metric_matrix(metric_map, ["123", "124"])
        self.assertEqual(matrix.shape, (2, 3))
        self.assertTrue(np.allclose(matrix[0], np.asarray([1.0, 2.0, 3.0], dtype=np.float64)))
        self.assertTrue(np.allclose(matrix[1], np.asarray([4.0, 5.0, 6.0], dtype=np.float64)))

    def test_percentile_rank_lines_sorts_row_percentiles(self):
        matrix = np.asarray(
            [
                [1.0, 3.0, 5.0, 7.0],
                [2.0, 4.0, 6.0, 8.0],
                [0.0, 10.0, 20.0, 30.0],
            ],
            dtype=np.float64,
        )
        ranked = self.mod.percentile_rank_lines(matrix, percentiles=(50.0, 75.0))
        self.assertTrue(np.allclose(ranked[50.0], np.sort(np.asarray([4.0, 5.0, 15.0], dtype=np.float64))))
        self.assertTrue(np.allclose(ranked[75.0], np.sort(np.asarray([5.5, 6.5, 22.5], dtype=np.float64))))

    def test_palette_uses_saturated_non_green_colors(self):
        palette = list(self.mod.PALETTE)
        self.assertEqual(len(palette), 6)
        self.assertNotIn("#2E8B57", palette)
        self.assertNotIn("#7A7A7A", palette)

    def test_plot_percentile_ranks_writes_svg_only_with_larger_text(self):
        ranked_lines = {
            80.0: np.asarray([1.0, 2.0, 3.0], dtype=np.float64),
            90.0: np.asarray([1.5, 2.5, 3.5], dtype=np.float64),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "demo_percentile_ranks"
            self.mod.plot_percentile_ranks(
                ranked_lines,
                dataset_label="demo",
                out_path=out_path,
                percentiles=(80.0, 90.0),
            )
            svg_path = out_path.with_suffix(".svg")
            self.assertTrue(svg_path.exists())
            self.assertFalse(out_path.with_suffix(".png").exists())
            self.assertFalse(out_path.with_suffix(".pdf").exists())
            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertIn("<text", svg_text)
            self.assertIn("Demo combo percentile ranks", svg_text)
            self.assertIn("font-size: 16px", svg_text)


if __name__ == "__main__":
    unittest.main()
