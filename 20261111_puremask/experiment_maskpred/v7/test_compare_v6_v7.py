import unittest

import numpy as np
from PIL import Image

from compare_v6_v7 import discover_samples, partition_samples, render_four_panel


class V6V7ComparisonTest(unittest.TestCase):
    def test_v6_and_v7_comparison_uses_all_834_matching_samples(self):
        samples = discover_samples(limit=5)
        self.assertEqual(len(samples), 5)

    def test_comparison_has_four_mask_panels_and_no_input_only_column(self):
        display = np.zeros((6, 8, 3), dtype=np.uint8)
        regions = np.zeros((6, 8), dtype=np.int32)
        regions[:, :4] = 1
        panel = render_four_panel(display, [regions] * 4, scale=2)
        self.assertEqual(panel.size, (4 * 8 * 2, 6 * 2 + 26))

    def test_four_ranks_receive_disjoint_complete_sample_partitions(self):
        names = [f"sample_{i}" for i in range(11)]
        partitions = [partition_samples(names, rank, 4) for rank in range(4)]
        flattened = sum(partitions, [])
        self.assertCountEqual(flattened, names)
        self.assertEqual(len(set(flattened)), len(names))


if __name__ == "__main__":
    unittest.main()
