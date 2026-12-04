import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import train_exp_c


class FastStartTest(unittest.TestCase):
    def test_exp_c_disables_full_dataset_file_validation(self):
        with patch.object(train_exp_c, "run_exp_b") as trainer:
            args = Namespace(config=Path("config_exp_c.json"), output=None,
                             device=None)
            train_exp_c.run(args)
        self.assertFalse(trainer.call_args.kwargs["validate_dataset_files"])

    def test_build_dataset_can_defer_missing_file_errors_to_sample_loading(self):
        from pathlib import Path
        import sys

        v5_dir = Path(train_exp_c.__file__).resolve().parents[2] / "v5"
        sys.path.insert(0, str(v5_dir))
        sys.path.insert(0, str(v5_dir.parent / "v4"))
        from exp_b.train_exp_b import build_dataset

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "sample", "split", "image_norm_srgb", "mask", "instance_ids"])
                writer.writeheader()
                writer.writerow({"sample": "sample_1", "split": "train",
                                 "image_norm_srgb": "missing.png", "mask": "missing_mask.png",
                                 "instance_ids": "missing_ids.png"})
            dataset = build_dataset(manifest, "train", "image_norm_srgb",
                                    True, validate_files=False)
            self.assertEqual(len(dataset), 1)
            with self.assertRaises(FileNotFoundError):
                build_dataset(manifest, "train", "image_norm_srgb", True,
                              validate_files=True)


if __name__ == "__main__":
    unittest.main()
