import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-l2norm-thsearch/analyze_chained_threshold_groups.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("analyze_chained_threshold_groups", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AnalyzeChainedThresholdGroupsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_combo_channels_decodes_token_digits(self):
        self.assertEqual(self.mod.combo_channels("149"), [1, 4, 9])

    def test_chained_threshold_groups_uses_adjacent_delta_rule(self):
        threshold_by_combo = {
            "123": 0.10,
            "124": 0.16,
            "125": 0.24,
            "126": 0.40,
            "127": 0.47,
            "128": 0.60,
        }
        groups = self.mod.chained_threshold_groups(
            threshold_by_combo,
            max_delta=0.08,
            max_group_span=0.2,
            min_combo_count=2,
        )
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["combo_tokens"], ["123", "124", "125"])
        self.assertEqual(groups[0]["combo_channels"], [[1, 2, 3], [1, 2, 4], [1, 2, 5]])
        self.assertTrue(np.allclose(groups[0]["pure_threshold_values"], [0.10, 0.16, 0.24]))
        self.assertTrue(np.isclose(groups[0]["pure_threshold_median"], 0.16))
        self.assertEqual(groups[1]["combo_tokens"], ["126", "127"])

    def test_chained_threshold_groups_splits_when_total_span_exceeds_limit(self):
        threshold_by_combo = {
            "123": 0.10,
            "124": 0.16,
            "125": 0.24,
            "126": 0.31,
            "127": 0.35,
        }
        groups = self.mod.chained_threshold_groups(
            threshold_by_combo,
            max_delta=0.08,
            max_group_span=0.2,
            min_combo_count=2,
        )
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["combo_tokens"], ["123", "124", "125"])
        self.assertEqual(groups[1]["combo_tokens"], ["126", "127"])

    def test_evaluate_group_records_mix_percentiles_and_channels(self):
        group = {
            "combo_tokens": ["123", "124"],
            "combo_channels": [[1, 2, 3], [1, 2, 4]],
            "pure_threshold_values": [0.4, 0.5],
            "pure_threshold_median": 0.45,
            "combo_count": 2,
            "pure_threshold_min": 0.4,
            "pure_threshold_max": 0.5,
            "pure_threshold_mean": 0.45,
            "pure_threshold_std": 0.05,
        }
        pure_metric_map = {
            "123": np.asarray([0.1, 0.2, 0.6], dtype=np.float64),
            "124": np.asarray([0.3, 0.4, 0.7], dtype=np.float64),
        }
        mix_metric_map = {
            "123": np.asarray([0.2, 0.5, 0.8], dtype=np.float64),
            "124": np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        }
        out = self.mod.evaluate_group_on_datasets(group, pure_metric_map=pure_metric_map, mix_metric_map=mix_metric_map)
        per_combo = {row["combo_token"]: row for row in out["per_combo"]}
        self.assertEqual(per_combo["123"]["combo_channels"], [1, 2, 3])
        self.assertTrue(np.isclose(per_combo["123"]["mix_percentile_of_threshold"], 100.0 / 3.0))
        self.assertTrue(np.isclose(per_combo["124"]["mix_percentile_of_threshold"], 100.0))
        self.assertTrue(np.isclose(out["mix_keep_rate_summary"]["median"], 2.0 / 3.0))

    def test_plotters_write_png_outputs(self):
        threshold_by_combo = {
            "123": 0.10,
            "124": 0.16,
            "125": 0.24,
            "126": 0.40,
            "127": 0.47,
        }
        groups = [
            {
                "combo_tokens": ["123", "124", "125"],
                "combo_channels": [[1, 2, 3], [1, 2, 4], [1, 2, 5]],
                "pure_threshold_values": [0.10, 0.16, 0.24],
                "pure_threshold_median": 0.16,
                "pure_threshold_min": 0.10,
                "pure_threshold_max": 0.24,
                "pure_threshold_mean": 0.1666666667,
                "pure_threshold_std": 0.0573488351,
                "combo_count": 3,
                "mix_keep_rate_summary": {"median": 0.35},
                "per_combo": [
                    {"combo_token": "123", "combo_channels": [1, 2, 3], "mix_percentile_of_threshold": 20.0},
                    {"combo_token": "124", "combo_channels": [1, 2, 4], "mix_percentile_of_threshold": 35.0},
                    {"combo_token": "125", "combo_channels": [1, 2, 5], "mix_percentile_of_threshold": 42.0},
                ],
            },
            {
                "combo_tokens": ["126", "127"],
                "combo_channels": [[1, 2, 6], [1, 2, 7]],
                "pure_threshold_values": [0.40, 0.47],
                "pure_threshold_median": 0.435,
                "pure_threshold_min": 0.40,
                "pure_threshold_max": 0.47,
                "pure_threshold_mean": 0.435,
                "pure_threshold_std": 0.035,
                "combo_count": 2,
                "mix_keep_rate_summary": {"median": 0.55},
                "per_combo": [
                    {"combo_token": "126", "combo_channels": [1, 2, 6], "mix_percentile_of_threshold": 51.0},
                    {"combo_token": "127", "combo_channels": [1, 2, 7], "mix_percentile_of_threshold": 55.0},
                ],
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            self.mod.plot_threshold_groups(
                threshold_by_combo=threshold_by_combo,
                groups=groups,
                percentile=70.0,
                out_path=out_dir / "threshold_groups",
            )
            self.mod.plot_group_mix_percentiles(
                groups=groups,
                percentile=70.0,
                out_path=out_dir / "mix_group_percentiles",
            )
            self.assertTrue((out_dir / "threshold_groups.png").exists())
            self.assertTrue((out_dir / "mix_group_percentiles.png").exists())


if __name__ == "__main__":
    unittest.main()
