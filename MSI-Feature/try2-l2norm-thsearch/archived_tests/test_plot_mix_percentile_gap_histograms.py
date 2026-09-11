import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/plot_mix_percentile_gap_histograms.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("plot_mix_percentile_gap_histograms", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlotMixPercentileGapHistogramsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_extract_threshold_groups_from_summary_filters_target_size(self):
        payload = {
            "percentiles": [80.0],
            "threshold_group_size": 3,
            "threshold_groups": [
                {"group_size": 3, "combo_tokens": ["235", "256", "248"], "threshold_values": [1.1, 1.2, 1.3]},
                {"group_size": 2, "combo_tokens": ["123", "124"], "threshold_values": [0.3, 0.4]},
            ],
        }
        groups = self.mod.extract_threshold_groups(payload, percentile=80.0, group_size=3)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["combo_tokens"], ["235", "256", "248"])

    def test_build_point_rows_uses_gap_from_min_mix_percentile_per_group(self):
        groups = [
            {"combo_tokens": ["235", "256", "248"], "threshold_values": [1.1, 1.2, 1.3]},
            {"combo_tokens": ["356", "457", "467"], "threshold_values": [0.5, 0.6, 0.7]},
        ]
        mix_percentile_by_combo = {
            "235": 50.0,
            "256": 53.0,
            "248": 58.0,
            "356": 31.0,
            "457": 33.0,
            "467": 32.0,
        }
        rows = self.mod.build_point_rows(groups, mix_percentile_by_combo)
        self.assertEqual([row["combo_token"] for row in rows[:3]], ["235", "256", "248"])
        self.assertEqual([row["combo_token"] for row in rows[3:]], ["356", "457", "467"])
        self.assertEqual([row["mix_gap"] for row in rows[:3]], [0.0, 3.0, 8.0])
        self.assertEqual([row["mix_gap"] for row in rows[3:]], [0.0, 2.0, 1.0])

    def test_run_analysis_writes_summary_json_and_svg(self):
        payload = {
            "percentiles": [80.0],
            "threshold_group_size": 3,
            "threshold_groups": [
                {"group_size": 3, "combo_tokens": ["235", "256", "248"], "threshold_values": [1.1, 1.2, 1.3]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "input.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            out_dir = tmp / "out"
            self.mod.run_analysis(
                in_path,
                out_dir,
                percentile=80.0,
                group_size=3,
                mix_percentile_by_combo={"235": 50.0, "256": 53.0, "248": 58.0},
            )
            self.assertTrue((out_dir / "p80_size3_mix_gap_points.svg").exists())
            self.assertTrue((out_dir / "p80_size3_mix_gap_points_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
