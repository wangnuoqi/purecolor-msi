import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from compare_edge_split_v3 import render_triptych, save_png, split_on_long_edges


class EdgeSplitTests(unittest.TestCase):
    def test_curved_color_boundary_splits_region_without_straightening_it(self):
        height, width = 48, 64
        yy, xx = np.mgrid[:height, :width]
        boundary = 23 + np.rint(4 * np.sin(xx / 9)).astype(int)
        image = np.where((yy < boundary)[..., None], 225, 55).astype(np.uint8)
        image = np.repeat(image, 3, axis=2)
        regions = np.ones((height, width), dtype=np.int32)

        split, count = split_on_long_edges(regions, image, min_fraction=.1)

        labels, sizes = np.unique(split[split > 0], return_counts=True)
        self.assertGreaterEqual(count, 1)
        self.assertEqual(len(labels), 2)
        self.assertTrue(np.all(sizes >= int(np.ceil(height * width * .1))))
        for x in (8, 20, 32, 44, 56):
            upper = split[boundary[0, x] - 4, x]
            lower = split[boundary[0, x] + 4, x]
            self.assertNotEqual(upper, lower)

    def test_discards_piece_smaller_than_ten_percent_of_image(self):
        height, width = 48, 64
        yy, xx = np.mgrid[:height, :width]
        image = np.full((height, width, 3), 190, dtype=np.uint8)
        image[(xx - 32) ** 2 + (yy - 24) ** 2 <= 5 ** 2] = 25
        regions = np.ones((height, width), dtype=np.int32)

        split, count = split_on_long_edges(regions, image, min_fraction=.1)

        self.assertGreaterEqual(count, 0)
        self.assertFalse(np.any((split > 0) & ((xx - 32) ** 2 + (yy - 24) ** 2 < 4 ** 2)))

    def test_uniform_region_is_unchanged(self):
        image = np.full((48, 64, 3), 128, dtype=np.uint8)
        regions = np.ones((48, 64), dtype=np.int32)

        split, count = split_on_long_edges(regions, image, min_fraction=.1)

        self.assertEqual(count, 0)
        np.testing.assert_array_equal(split, regions)

    def test_png_save_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(b"old")
            save_png(Image.new("RGB", (4, 3), "white"), path)
            with Image.open(path) as image:
                self.assertEqual(image.size, (4, 3))

    def test_display_jpg_only_changes_visualization(self):
        image = np.full((48, 64, 3), 40, dtype=np.uint8)
        image[:24] = 220
        regions = np.ones((48, 64), dtype=np.int32)
        split, _ = split_on_long_edges(regions, image)

        dark_display = np.zeros_like(image)
        bright_display = np.full_like(image, 255)
        dark = render_triptych(dark_display, regions, split, .45, "test")
        bright = render_triptych(bright_display, regions, split, .45, "test")

        self.assertFalse(np.array_equal(np.asarray(dark), np.asarray(bright)))
        np.testing.assert_array_equal(split, split_on_long_edges(regions, image)[0])

if __name__ == "__main__":
    unittest.main()
