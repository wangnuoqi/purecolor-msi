import unittest

import numpy as np

from adaptive_debristle import adaptive_region_opening
from compare_opening import adaptive_open_regions


class AdaptiveDebristleTests(unittest.TestCase):
    def test_prunes_thin_branch_and_keeps_region_body(self):
        region = np.zeros((48, 64), np.uint8)
        region[12:36, 14:50] = 1
        region[22, 4:14] = 1
        cleaned, details = adaptive_region_opening(region, np.zeros((48, 64), np.uint8))
        self.assertEqual(cleaned[22, 7], 0)
        self.assertEqual(cleaned[24, 30], 1)
        self.assertGreater(details['pruned_branches'], 0)

    def test_preserves_wide_extension(self):
        region = np.zeros((48, 64), np.uint8)
        region[14:34, 8:34] = 1
        region[20:28, 34:58] = 1
        cleaned, _ = adaptive_region_opening(region, np.zeros((48, 64), np.uint8))
        self.assertEqual(cleaned[24, 52], 1)

    def test_image_edge_support_protects_thin_branch(self):
        region = np.zeros((48, 64), np.uint8)
        region[12:36, 14:50] = 1
        region[22, 4:14] = 1
        image = np.zeros((48, 64), np.uint8)
        image[:, 8] = 255
        cleaned, details = adaptive_region_opening(region, image)
        self.assertEqual(cleaned[22, 7], 1)
        self.assertGreater(details['edge_protected_branches'], 0)

    def test_drops_subthreshold_pieces_after_adaptive_pruning(self):
        regions = np.zeros((48, 64), np.int32)
        regions[12:36, 14:50] = 4
        regions[22, 4:14] = 4
        cleaned, _ = adaptive_open_regions(regions, np.zeros((48, 64), np.uint8), min_pixels=200)
        self.assertFalse((cleaned[:, :14] == 4).any())
        self.assertTrue((cleaned[:, 14:] == 4).any())


if __name__ == '__main__':
    unittest.main()
