import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class DualViewDatasetTest(unittest.TestCase):
    def test_dataset_pairs_raw_and_bilateral_views_with_aligned_flips(self):
        from data import DualViewDataset

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
            ids = np.tile(np.arange(64, dtype=np.uint8), (48, 1))
            Image.fromarray(image).save(root / "image.png")
            Image.fromarray(ids).save(root / "ids.png")
            with (root / "manifest.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("sample", "split", "image_norm_srgb", "instance_ids"))
                writer.writeheader()
                writer.writerow({"sample": "sample-1", "split": "train",
                                 "image_norm_srgb": "image.png", "instance_ids": "ids.png"})
            dataset = DualViewDataset(root / "manifest.csv", augment=True, seed=19)
            dataset.set_epoch(3)
            item = dataset[0]
            expected = image
            expected_filtered = cv2.bilateralFilter(image, 7, 40, 5)
            digest = hashlib.sha256(b"19:3:sample-1").digest()
            if digest[0] & 1:
                expected = expected[:, ::-1]
                expected_filtered = expected_filtered[:, ::-1]
            if digest[1] & 1:
                expected = expected[::-1]
                expected_filtered = expected_filtered[::-1]

            np.testing.assert_array_equal(item["rgb"].numpy().transpose(1, 2, 0), expected.astype(np.float32) / 255)
            np.testing.assert_array_equal(item["rgb_bilateral"].numpy().transpose(1, 2, 0),
                                          expected_filtered.astype(np.float32) / 255)
            self.assertEqual(tuple(item["instance_ids"].shape), (48, 64))

    def test_sample_hash_split_is_reproducible_and_disjoint(self):
        from data import split_rows

        rows = [{"sample": f"sample-{index}"} for index in range(100)]
        training, heldout = split_rows(rows, .2, 41)
        training_again, heldout_again = split_rows(rows, .2, 41)

        self.assertEqual(training, training_again)
        self.assertEqual(heldout, heldout_again)
        self.assertFalse({row["sample"] for row in training} &
                         {row["sample"] for row in heldout})
        self.assertTrue(training and heldout)


if __name__ == "__main__":
    unittest.main()
