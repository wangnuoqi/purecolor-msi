import unittest

import numpy as np

from debristle_masks import debristle_components, overlay_mask, select_large_components


class DebristleMaskTests(unittest.TestCase):
    def test_selects_every_region_meeting_area_threshold(self):
        groups = np.zeros((20, 30), dtype=np.int32)
        groups[1:11, 1:11] = 1
        groups[1:11, 15:25] = 2
        groups[15:17, 1:3] = 3

        components, selected = select_large_components(groups, area_percent=10)

        self.assertEqual(len(selected), 2)
        self.assertTrue(set(np.unique(components)[1:]) >= set(selected))
        self.assertTrue(all(np.count_nonzero(components == component_id) >= 60 for component_id in selected))

    def test_opening_removes_thin_spur_and_preserves_all_selected_components(self):
        components = np.zeros((24, 32), dtype=np.int32)
        components[3:15, 3:15] = 1
        components[7, 15:22] = 1
        components[3:15, 22:34] = 2

        cleaned, records = debristle_components(components, [1, 2], min_pixels=60)

        self.assertEqual(cleaned[7, 20], 0)
        self.assertEqual(cleaned[8, 8], 1)
        self.assertEqual(cleaned[8, 27], 2)
        self.assertEqual(set(np.unique(cleaned)), {0, 1, 2})
        self.assertEqual(len(records), 2)

    def test_region_that_would_fall_below_area_threshold_is_kept(self):
        components = np.zeros((12, 12), dtype=np.int32)
        components[5, 1:11] = 1

        cleaned, records = debristle_components(components, [1], min_pixels=10)

        np.testing.assert_array_equal(cleaned, components)
        self.assertIs(records[0]["reverted"], True)

    def test_selected_regions_receive_distinct_visual_colors(self):
        base = np.zeros((2, 4, 3), dtype=np.uint8)
        regions = np.array([[1, 1, 2, 2], [0, 0, 0, 0]], dtype=np.int32)

        rendered = overlay_mask(base, regions)

        self.assertFalse(np.array_equal(rendered[0, 0], rendered[0, 2]))


if __name__ == "__main__":
    unittest.main()
