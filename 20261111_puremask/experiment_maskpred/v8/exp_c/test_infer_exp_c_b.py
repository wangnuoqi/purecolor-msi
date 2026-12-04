from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


class ExpCBInferenceTest(unittest.TestCase):
    def test_cluster_workers_return_same_groups_as_inline_clustering(self):
        from exp_c.infer_exp_c_b import infer_groups
        from common.model import ContextUVRelation

        model = ContextUVRelation(embedding_dim=4, hidden=8).eval()
        rgb = np.random.default_rng(21).integers(0, 256, (4, 6, 3), dtype=np.uint8)
        expected = infer_groups(model, rgb, torch.device("cpu"), chunk=8, threshold=.5)

        with ThreadPoolExecutor(max_workers=2) as executor:
            future = infer_groups(model, rgb, torch.device("cpu"), chunk=8,
                                  threshold=.5, cluster_executor=executor)
            actual = future.result()

        np.testing.assert_array_equal(actual, expected)

    def test_comparison_has_only_input_and_mask_overlay_panels(self):
        from exp_c.infer_exp_c_b import comparison_image

        image = np.full((4, 6, 3), 80, dtype=np.uint8)
        regions = np.zeros((4, 6), dtype=np.int32)
        regions[1:3, 1:3] = 1
        regions[1:3, 4:6] = 2

        result = comparison_image(image, regions, scale=2)

        self.assertEqual(result.size, (6 * 2 * 2, 4 * 2 + 24))
        left = np.asarray(result.crop((0, 24, 12, 32)))
        right = np.asarray(result.crop((12, 24, 24, 32)))
        expected_left = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
        np.testing.assert_array_equal(left, expected_left)
        self.assertFalse(np.array_equal(right, expected_left))
        region_one = right[2:4, 2:4]
        region_two = right[2:4, 8:10]
        self.assertTrue(np.all(region_one == region_one[0, 0]))
        self.assertTrue(np.all(region_two == region_two[0, 0]))
        self.assertFalse(np.array_equal(region_one[0, 0], region_two[0, 0]))

    def test_v7_cleaning_keeps_large_regions_and_drops_small_components(self):
        from exp_c.infer_exp_c_b import clean_large_regions

        groups = np.zeros((20, 20), dtype=np.int32)
        groups[2:18, 2:18] = 1
        groups[0:2, 0:2] = 2

        actual = clean_large_regions(groups, min_fraction=.1, kernel_size=5)

        self.assertGreater(np.count_nonzero(actual), 0)
        self.assertFalse(np.any(actual[0:2, 0:2]))
        self.assertTrue(np.all(actual[6:14, 6:14] > 0))

    def test_overwrite_requires_flag_and_replaces_existing_infer_directory(self):
        from exp_c.infer_exp_c_b import prepare_output_directory

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result"
            output.mkdir()
            (output / "stale.txt").write_text("old run")

            with self.assertRaises(FileExistsError):
                prepare_output_directory(output, overwrite=False)

            prepare_output_directory(output, overwrite=True)

            self.assertTrue(output.is_dir())
            self.assertFalse((output / "stale.txt").exists())


if __name__ == "__main__":
    unittest.main()
