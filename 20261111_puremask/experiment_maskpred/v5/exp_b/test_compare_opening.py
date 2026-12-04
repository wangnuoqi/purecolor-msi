import unittest
import numpy as np
from compare_opening import open_regions, region_overlay


class OpeningComparisonTests(unittest.TestCase):
    def test_drops_separate_small_pieces_even_when_same_id_total_exceeds_threshold(self):
        ids = np.zeros((40, 50), np.int32)
        ids[2:14, 2:14] = 7
        ids[23:35, 2:14] = 7
        ids[2:25, 25:45] = 100
        for size in (3, 5):
            result = open_regions(ids, size, min_pixels=200)
            self.assertFalse((result == 7).any())
            self.assertTrue((result == 100).any())

    def test_diagonal_contact_does_not_join_subthreshold_pieces(self):
        ids = np.zeros((30, 30), np.int32)
        ids[1:11, 1:11] = 7
        ids[11:21, 11:21] = 7
        result = open_regions(ids, 3, min_pixels=150)
        self.assertFalse(result.any())

    def test_each_region_opens_independently_without_fallback(self):
        ids = np.zeros((25, 35), np.int32)
        ids[3:16, 3:15] = 7
        ids[8, 15:21] = 7
        ids[3:16, 21:33] = 100
        ids[21, 2:12] = 200
        for size in (3, 5):
            result = open_regions(ids, size)
            self.assertEqual(result[8, 19], 0)
            self.assertEqual(result[8, 8], 7)
            self.assertEqual(result[8, 27], 100)
            self.assertFalse((result == 200).any())
            self.assertTrue(np.all((result == 0) | (result == ids)))

    def test_palette_does_not_shift_when_a_region_disappears(self):
        base = np.zeros((2, 2, 3), np.uint8)
        raw = np.array([[7, 100], [0, 0]])
        cleaned = np.array([[0, 100], [0, 0]])
        a = region_overlay(base, raw, [7, 100])
        b = region_overlay(base, cleaned, [7, 100])
        np.testing.assert_array_equal(a[0, 1], b[0, 1])


if __name__ == '__main__':
    unittest.main()
