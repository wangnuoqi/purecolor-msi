import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/search_stage2_eps.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("search_stage2_eps", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class SearchStage2EpsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_summarize_eps_candidate_computes_mean_gap(self):
        row = self.mod.summarize_eps_candidate(
            combo_token="278",
            eps=0.006,
            pure_ratios=[0.6, 0.4, 0.5],
            mix_ratios=[0.1, 0.2, 0.0],
        )

        self.assertEqual(row["combo_token"], "278")
        self.assertAlmostEqual(row["pure_mean_ratio"], 0.5, places=7)
        self.assertAlmostEqual(row["mix_mean_ratio"], 0.1, places=7)
        self.assertAlmostEqual(row["mean_gap"], 0.4, places=7)
        self.assertEqual(row["pure_ratio_values"], [0.6, 0.4, 0.5])
        self.assertEqual(row["mix_ratio_values"], [0.1, 0.2, 0.0])

    def test_select_best_eps_prefers_largest_gap(self):
        rows = [
            {"combo_token": "278", "eps": 0.004, "mean_gap": 0.20, "pure_mean_ratio": 0.35, "mix_mean_ratio": 0.15},
            {"combo_token": "278", "eps": 0.006, "mean_gap": 0.40, "pure_mean_ratio": 0.50, "mix_mean_ratio": 0.10},
            {"combo_token": "278", "eps": 0.008, "mean_gap": 0.25, "pure_mean_ratio": 0.55, "mix_mean_ratio": 0.30},
        ]

        best = self.mod.select_best_eps(rows)

        self.assertEqual(best["eps"], 0.006)
        self.assertAlmostEqual(best["mean_gap"], 0.40, places=7)

    def test_select_best_eps_breaks_ties_by_higher_pure_then_lower_mix(self):
        rows = [
            {"combo_token": "267", "eps": 0.004, "mean_gap": 0.30, "pure_mean_ratio": 0.45, "mix_mean_ratio": 0.15},
            {"combo_token": "267", "eps": 0.006, "mean_gap": 0.30, "pure_mean_ratio": 0.50, "mix_mean_ratio": 0.20},
            {"combo_token": "267", "eps": 0.008, "mean_gap": 0.30, "pure_mean_ratio": 0.50, "mix_mean_ratio": 0.22},
        ]

        best = self.mod.select_best_eps(rows)

        self.assertEqual(best["eps"], 0.006)

    def test_evaluate_combo_eps_grid_reuses_stage1_results_across_eps_candidates(self):
        combo_spec = SimpleNamespace(combo_token="278", stage1_threshold=1.23)
        stage1_config = self.mod.Stage1Config()
        eps_grid = np.asarray([0.004, 0.006, 0.008], dtype=np.float64)
        call_counts = {"stage1": 0, "stage2": 0}

        def fake_stage1(cube, combo_spec, stage1_config, coord_mode):
            call_counts["stage1"] += 1
            return SimpleNamespace(
                selected_patch_ids=[0, 1],
                patch_features=[SimpleNamespace(coord=np.asarray([0.1, 0.2])), SimpleNamespace(coord=np.asarray([0.3, 0.4]))],
                patch_bboxes=[(0, 0, 1, 1), (1, 1, 2, 2)],
            )

        def fake_stage2(image_shape, stage1_result, stage2_config):
            call_counts["stage2"] += 1
            return SimpleNamespace(
                clustered_patch_ids=[0],
                clustered_patch_ratio=0.5,
                pure_area_ratio=0.25,
            )

        original_stage1 = self.mod.run_stage1_for_combo
        original_stage2 = self.mod.run_stage2_for_combo
        original_load = self.mod.np.load
        self.mod.run_stage1_for_combo = fake_stage1
        self.mod.run_stage2_for_combo = fake_stage2
        self.mod.np.load = lambda path: np.zeros((4, 4, 3), dtype=np.float32)
        try:
            cache = self.mod._cache_stage1_results(
                datasets=(("pure", [Path("pure_a.npy")]), ("mix", [Path("mix_a.npy")])),
                combo_spec=combo_spec,
                stage1_config=stage1_config,
                coord_mode="sum_ratio",
            )
            rows = self.mod._evaluate_combo_eps_grid(
                stage1_cache=cache,
                combo_spec=combo_spec,
                eps_grid=eps_grid,
                min_samples=2,
                coord_mode="sum_ratio",
                combo_index=1,
                total_combos=3,
            )
        finally:
            self.mod.run_stage1_for_combo = original_stage1
            self.mod.run_stage2_for_combo = original_stage2
            self.mod.np.load = original_load

        self.assertEqual(call_counts["stage1"], 2)
        self.assertEqual(call_counts["stage2"], 6)
        self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()
