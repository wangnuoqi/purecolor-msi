import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/try2-thsearch/visualize_consistency_patches.py")


def load_module():
    spec = importlib.util.spec_from_file_location("visualize_consistency_patches", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class VisualizeConsistencyPatchesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_intersection_patch_ids_uses_all_combos(self):
        selected_patch_ids = {
            "123": {0, 1, 2, 4},
            "124": {1, 2, 3, 4},
            "125": {1, 2, 4},
        }
        result = self.mod.intersection_patch_ids(selected_patch_ids, ["123", "124", "125"])
        self.assertEqual(result, {1, 2, 4})

    def test_intersection_patch_ids_supports_fraction(self):
        selected_patch_ids = {
            "123": {0, 1, 2, 4},
            "124": {1, 2, 3, 4},
            "125": {1, 2, 4},
            "126": {1, 4},
        }
        result = self.mod.intersection_patch_ids(selected_patch_ids, ["123", "124", "125", "126"], min_combo_fraction=0.75)
        self.assertEqual(result, {1, 2, 4})

    def test_mask_from_patch_ids_marks_patch_bbox_union(self):
        patch_bboxes = [
            (0, 0, 2, 2),
            (2, 0, 4, 2),
            (0, 2, 2, 4),
            (2, 2, 4, 4),
        ]
        mask = self.mod.mask_from_patch_ids((4, 4), patch_bboxes, {1, 2})
        expected = np.zeros((4, 4), dtype=bool)
        expected[0:2, 2:4] = True
        expected[2:4, 0:2] = True
        self.assertTrue(np.array_equal(mask, expected))

    def test_overlay_summary_contains_consistency_ratio(self):
        summary = self.mod.build_overlay_summary(
            image_name="x.npy",
            dataset_label="pure",
            combo_tokens=["123", "124", "125"],
            intersection_ids={1, 2},
            patch_count=8,
        )
        self.assertEqual(summary["image_name"], "x.npy")
        self.assertEqual(summary["dataset"], "pure")
        self.assertEqual(summary["combo_count"], 3)
        self.assertEqual(summary["intersection_patch_count"], 2)
        self.assertTrue(np.isclose(summary["consistency_ratio"], 0.25))

    def test_aggregate_patch_metrics_uses_mean_over_combos(self):
        metrics_by_combo = {
            "123": np.asarray([0.4, 1.0, 2.0], dtype=np.float64),
            "124": np.asarray([0.6, 0.8, 2.2], dtype=np.float64),
            "125": np.asarray([0.5, 1.2, 1.8], dtype=np.float64),
        }
        result = self.mod.aggregate_patch_metrics(metrics_by_combo, ["123", "124", "125"], {0, 2})
        self.assertEqual([item["patch_id"] for item in result], [0, 2])
        self.assertTrue(np.isclose(result[0]["metric"], 0.5))
        self.assertTrue(np.isclose(result[1]["metric"], 2.0))


if __name__ == "__main__":
    unittest.main()
