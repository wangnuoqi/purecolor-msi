import unittest

import numpy as np

import plot_patch_chromaticity as ppc


class PlotPatchChromaticityTest(unittest.TestCase):
    def test_patch_channel_means(self):
        msi = np.arange(4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
        means = ppc.compute_patch_means(msi, patch_size=2)

        self.assertEqual(means.shape, (4, 3))
        np.testing.assert_allclose(means[0], msi[:2, :2, :].mean(axis=(0, 1)))
        np.testing.assert_allclose(means[-1], msi[2:4, 2:4, :].mean(axis=(0, 1)))

    def test_chromaticity_xy(self):
        patch_means = np.array(
            [
                [2.0, 1.0, 1.0],
                [1.0, 1.0, 2.0],
            ],
            dtype=np.float32,
        )

        xy = ppc.compute_chromaticity_xy(patch_means, (0, 1, 2))

        np.testing.assert_allclose(xy[0], [0.5, 0.25])
        np.testing.assert_allclose(xy[1], [0.25, 0.25])

    def test_score_combo_prefers_larger_principal_axis_spread(self):
        patch_means = np.array(
            [
                [10.0, 1.0, 1.0, 1.0],
                [8.0, 2.0, 1.0, 1.0],
                [6.0, 3.0, 1.0, 1.0],
                [4.0, 4.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )

        wide = ppc.score_combo_spread(patch_means, (0, 1, 2))
        narrow = ppc.score_combo_spread(patch_means, (1, 2, 3))

        self.assertGreater(wide, narrow)

    def test_select_best_combo_returns_expected_combo(self):
        patch_means = np.array(
            [
                [10.0, 1.0, 1.0, 1.0],
                [8.0, 2.0, 1.0, 1.0],
                [6.0, 3.0, 1.0, 1.0],
                [4.0, 4.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        combos = [(0, 1, 2), (1, 2, 3)]

        best_combo, best_score = ppc.select_best_combo(patch_means, combos)

        self.assertEqual(best_combo, (0, 1, 2))
        self.assertGreater(best_score, 0.0)


if __name__ == "__main__":
    unittest.main()
