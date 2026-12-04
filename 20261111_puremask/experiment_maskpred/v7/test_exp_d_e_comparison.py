import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


class FourPanelTest(unittest.TestCase):
    def test_first_panel_is_unfiltered_input(self):
        from compare_exp_d_e import render_four_panel

        display = np.array([[[20, 40, 60], [80, 100, 120]]], dtype=np.uint8)
        regions = np.array([[1, 0]], dtype=np.int32)
        panel = np.asarray(render_four_panel(display, regions, regions, regions,
                                              scale=2))
        np.testing.assert_array_equal(panel[26:28, 0:2],
                                      np.repeat(np.repeat(display[:, 0:1], 2, axis=0),
                                                2, axis=1))
        self.assertEqual(panel.shape, (28, 16, 3))


if __name__ == "__main__":
    unittest.main()
