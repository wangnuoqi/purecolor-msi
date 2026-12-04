import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageChops

from exp_a.preview import fuse_regions, region_overlay, render_comparison
from exp_a.run_all import discover_cases


class FuseRegionsTests(unittest.TestCase):
    def test_batch_discovers_exactly_matching_v6_inputs_and_comparisons(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("b", "e", "triptych"):
                (root / folder).mkdir()
                (root / folder / "sample.png").touch()
            self.assertEqual([path.stem for path in discover_cases(
                root / "b", root / "e", root / "triptych")], ["sample"])
            (root / "triptych" / "sample.png").unlink()
            with self.assertRaises(ValueError):
                discover_cases(root / "b", root / "e", root / "triptych")

    def test_addition_area_is_counted_per_original_source_region(self):
        b = np.zeros((10, 10), dtype=np.int32)
        b[4, 4] = 7
        e = np.zeros_like(b)
        e[4, 1:8] = 2
        e[0, :6] = 3

        fused, added = fuse_regions(b, e)

        self.assertEqual(added.sum(), 6)
        self.assertTrue(added[4, 1:4].all())
        self.assertTrue(added[4, 5:8].all())
        self.assertFalse(fused[0].any())

    def test_opens_each_addition_before_the_area_filter(self):
        b = np.zeros((20, 20), dtype=np.int32)
        b[4, 1:5] = 1
        b[10, 2:6] = 2
        c = b.copy()
        c[5:12, 5:12] = 1
        c[8, 12:18] = 1
        c[11:16, 2:7] = 2

        fused, added = fuse_regions(b, c, open_additions=True)

        np.testing.assert_array_equal(fused[b > 0], b[b > 0])
        self.assertTrue(added[8, 8])
        self.assertFalse(added[8, 12:].any())
        self.assertFalse(added[c == 2].any())


    def test_rejects_source_region_that_only_touches_b(self):
        b = np.zeros((10, 10), dtype=np.int32)
        b[4, :5] = 7
        e = np.zeros_like(b)
        e[4:6, :5] = 1
        e[3, :5] = 2

        fused, added = fuse_regions(b, e)

        self.assertTrue(added[5, :5].all())
        np.testing.assert_array_equal(fused[3], b[3])
        self.assertEqual(added.sum(), 5)

    def test_drops_source_addition_above_twenty_percent(self):
        b = np.zeros((10, 10), dtype=np.int32)
        e = b.copy()
        b[2, 0] = 7
        b[8, 0] = 7
        e[2, 0] = 1
        e[8, 0] = 2
        e[:2] = 1
        e[5:7] = 2
        e[7, 0] = 2

        fused, added = fuse_regions(b, e)

        self.assertEqual(np.count_nonzero(added), 20)
        self.assertTrue(added[:2].all())
        self.assertFalse(added[5:].any())

    def test_preserves_b_colors_and_uses_largest_overlap_color_for_additions(self):
        from exp_a.preview import fusion_display_regions

        b = np.zeros((10, 10), dtype=np.int32)
        b[4, :2] = 3
        b[4, 2:] = 7
        e = np.zeros_like(b)
        e[3:5, :5] = 1
        e[3:5, 5:9] = 2
        e[5, 5] = 2

        fused, added = fuse_regions(b, e)
        visible = fusion_display_regions(b, e, fused)
        display = np.zeros((10, 10, 3), dtype=np.uint8)
        original = Image.new("RGB", (90, 58), (12, 34, 56))
        result = render_comparison(original, display, visible)

        self.assertEqual(added.sum(), 10)
        np.testing.assert_array_equal(visible > 0, fused > 0)
        self.assertEqual(result.size, (120, 58))
        self.assertIsNone(ImageChops.difference(
            result.crop((0, 0, original.width, original.height)), original).getbbox())
        np.testing.assert_array_equal(visible[b > 0], b[b > 0])
        self.assertTrue(np.all(visible[added] == 7))
        rendered = np.array(result)[28::3, 90::3]
        base = np.array(region_overlay(display, b))
        np.testing.assert_array_equal(rendered[b > 0], base[b > 0])
        np.testing.assert_array_equal(rendered[3, 0], base[4, 2])


    def test_preserves_original_b_colors_when_there_are_no_additions(self):
        from exp_a.preview import fusion_display_regions

        b = np.zeros((10, 10), dtype=np.int32)
        b.flat[:40] = 1
        e = np.zeros_like(b)
        e.flat[:18] = 4
        e.flat[18:29] = 5
        e.flat[29:39] = 6

        fused, added = fuse_regions(b, e)
        visible = fusion_display_regions(b, e, fused)

        self.assertFalse(added.any())
        np.testing.assert_array_equal(visible, b)

    def test_colors_additions_at_the_forty_percent_overlap_boundary(self):
        from exp_a.preview import fusion_display_regions

        b = np.zeros((10, 10), dtype=np.int32)
        b[4, :3] = 1
        b[4, 3:5] = 2
        e = np.zeros_like(b)
        e[4:7, :5] = 3

        fused, added = fuse_regions(b, e)
        visible = fusion_display_regions(b, e, fused)
        self.assertEqual(added.sum(), 10)
        np.testing.assert_array_equal(visible[added], fused[added])

        b[4, :4] = 1
        fused, added = fuse_regions(b, e)
        visible = fusion_display_regions(b, e, fused)
        self.assertEqual(added.sum(), 10)
        self.assertTrue(np.all(visible[added] == 1))
        np.testing.assert_array_equal(visible[b > 0], b[b > 0])


    def test_addition_reusing_b_color_preserves_all_b_pixels(self):
        from exp_a.preview import fusion_display_regions

        b = np.zeros((10, 10), dtype=np.int32)
        b.flat[:26] = 1
        e = np.zeros_like(b)
        e.flat[:11] = 3
        e.flat[11:26] = 4
        e.flat[26:41] = 3

        fused, added = fuse_regions(b, e)
        visible = fusion_display_regions(b, e, fused)

        self.assertEqual(added.sum(), 15)
        np.testing.assert_array_equal(visible[b > 0], b[b > 0])
        self.assertTrue(np.all(visible[added] == 1))


    def test_large_source_region_gets_new_color_despite_overlapping_b(self):
        from exp_a.preview import fusion_display_regions

        b = np.zeros((10, 10), dtype=np.int32)
        b[4, :5] = 1
        c = np.zeros_like(b)
        c[4:6, :5] = 2

        for extra in (0, 1):
            with self.subTest(extra=extra):
                c[6, 0] = 2 if extra else 0
                fused, added = fuse_regions(b, c)
                visible = fusion_display_regions(
                    b, c, fused, new_color_above_source_fraction=.10)
                expected = fused[added] if extra else b[4, :5]
                np.testing.assert_array_equal(visible[added], expected)
                np.testing.assert_array_equal(visible[b > 0], b[b > 0])


if __name__ == "__main__":
    unittest.main()
