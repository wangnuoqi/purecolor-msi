import unittest
from argparse import Namespace
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
spec = importlib.util.spec_from_file_location(
    "v7_exp_b_train", ROOT / "train_exp_b.py")
train_exp_b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_exp_b)


class ExpBFastStartTest(unittest.TestCase):
    def test_exp_b_disables_full_dataset_file_validation(self):
        args = Namespace(config="config_exp_b.json", output="run", device=None,
                         resume=True)
        with patch.object(train_exp_b, "run_relation_training") as trainer:
            train_exp_b.run(args)
        self.assertFalse(trainer.call_args.kwargs["validate_dataset_files"])


if __name__ == "__main__":
    unittest.main()
