import unittest

import torch

from maskpred.features import rgb_luma


class LumaColorSpaceTests(unittest.TestCase):
    def test_display_p3_luma_is_linearized_and_uses_p3_primaries(self):
        rgb = torch.tensor([[[[1.0]], [[0.0]], [[0.0]]]])
        y = rgb_luma(rgb, color_space="display_p3")
        self.assertAlmostEqual(float(y.item()), 0.22897456, places=6)

    def test_srgb_luma_keeps_existing_bt601_behavior(self):
        rgb = torch.tensor([[[[1.0]], [[0.0]], [[0.0]]]])
        y = rgb_luma(rgb, color_space="srgb")
        self.assertAlmostEqual(float(y.item()), 0.299, places=6)


if __name__ == "__main__":
    unittest.main()
