import unittest

import numpy as np

import plot_cross_image_combo_diff as picd


class PlotCrossImageComboDiffTest(unittest.TestCase):
    def test_histogram_distance_zero_for_identical_points(self):
        points = np.array(
            [
                [0.1, 0.2],
                [0.2, 0.3],
                [0.3, 0.1],
            ],
            dtype=np.float32,
        )

        score = picd.pairwise_cloud_distance([points, points], bins=8)

        self.assertAlmostEqual(score, 0.0)

    def test_pairwise_cloud_distance_prefers_more_separated_clouds(self):
        points_a = np.array([[0.05, 0.05], [0.08, 0.07], [0.1, 0.09]], dtype=np.float32)
        points_b = np.array([[0.45, 0.45], [0.48, 0.46], [0.5, 0.49]], dtype=np.float32)
        points_c = np.array([[0.8, 0.1], [0.82, 0.12], [0.84, 0.11]], dtype=np.float32)

        far_score = picd.pairwise_cloud_distance([points_a, points_b, points_c], bins=8)
        near_score = picd.pairwise_cloud_distance([points_a, points_a + 0.01, points_a + 0.02], bins=8)

        self.assertGreater(far_score, near_score)

    def test_rank_combos_returns_highest_scoring_combo_first(self):
        patch_means_list = [
            np.array(
                [
                    [10.0, 1.0, 1.0, 5.0],
                    [9.0, 1.0, 1.0, 5.0],
                    [8.0, 1.0, 1.0, 5.0],
                ],
                dtype=np.float32,
            ),
            np.array(
                [
                    [1.0, 10.0, 1.0, 5.0],
                    [1.0, 9.0, 1.0, 5.0],
                    [1.0, 8.0, 1.0, 5.0],
                ],
                dtype=np.float32,
            ),
            np.array(
                [
                    [1.0, 1.0, 10.0, 5.0],
                    [1.0, 1.0, 9.0, 5.0],
                    [1.0, 1.0, 8.0, 5.0],
                ],
                dtype=np.float32,
            ),
        ]
        combos = [(0, 1, 2), (0, 1, 3)]

        ranked = picd.rank_combos_by_cross_image_difference(patch_means_list, combos, bins=8)

        self.assertEqual(ranked[0][0], (0, 1, 2))
        self.assertGreaterEqual(ranked[0][1], ranked[1][1])


if __name__ == "__main__":
    unittest.main()
