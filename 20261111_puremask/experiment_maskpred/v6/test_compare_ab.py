import unittest

import numpy as np
from PIL import Image

from compare_ab_v3 import render_triptych


class TriptychTest(unittest.TestCase):
    def test_renders_input_a_b_at_matching_size(self):
        base = np.full((4, 5, 3), 80, dtype=np.uint8)
        a = np.ones((4, 5), dtype=np.int32)
        b = np.zeros((4, 5), dtype=np.int32)
        image = render_triptych(base, a, b)
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.size, (15, 26))
        pixels = np.asarray(image)
        self.assertTrue(np.array_equal(pixels[22:, :5], base))
        self.assertFalse(np.array_equal(pixels[22:, 5:10], base))
        self.assertTrue(np.array_equal(pixels[22:, 10:15], base))

    def test_rejects_mismatched_region_size(self):
        base = np.zeros((4, 5, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            render_triptych(base, np.zeros((3, 5)), np.zeros((4, 5)))


if __name__ == "__main__":
    unittest.main()
