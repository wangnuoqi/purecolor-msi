"""Checks that fusion uses the exact regions displayed in the V6 triptych."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from preview import fuse_regions
from v6_maps import decode_panel_regions


ROOT = Path(__file__).resolve().parents[2]
TRIPTYCH = (ROOT / "v6/results/"
            "v3_exp_b_raw_exp_e_filtered_5x5_area10_triptych/comparison")
DISPLAY = ROOT.parent / "data/v3/jpg"


class V6MapsTest(unittest.TestCase):
    def test_000752_b_has_two_regions(self):
        stem = "000752_IMG20251229163808"
        with Image.open(TRIPTYCH / f"{stem}.png") as image:
            triptych = image.convert("RGB")
        with Image.open(DISPLAY / f"{stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"))
        b = decode_panel_regions(triptych, display, panel=1)
        self.assertEqual(dict(zip(*np.unique(b, return_counts=True))),
                         {0: 708, 1: 1131, 2: 1233})
        e = decode_panel_regions(triptych, display, panel=2)
        fused, _ = fuse_regions(b, e)
        np.testing.assert_array_equal(fused, b)
        np.testing.assert_array_equal(fused[b > 0], b[b > 0])

    def test_000749_e_matches_its_display(self):
        stem = "000749_IMG20251229163759"
        with Image.open(TRIPTYCH / f"{stem}.png") as image:
            triptych = image.convert("RGB")
        with Image.open(DISPLAY / f"{stem}.jpg") as image:
            display = np.asarray(image.convert("RGB"))
        b = decode_panel_regions(triptych, display, panel=1)
        e = decode_panel_regions(triptych, display, panel=2)
        self.assertEqual(dict(zip(*np.unique(e, return_counts=True))),
                         {0: 593, 1: 2479})
        fused, _ = fuse_regions(b, e)
        card = np.s_[38:44, 18:29]
        self.assertFalse(np.any(b[card]))
        self.assertFalse(np.any(e[card]))
        self.assertFalse(np.any(fused[card]))


if __name__ == "__main__":
    unittest.main()
