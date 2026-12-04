import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "v5" / "exp_b"))
from train_exp_b import restore_checkpoint


class DummyScaler:
    def __init__(self):
        self.state = None

    def load_state_dict(self, state):
        self.state = state


class ResumeCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "architecture": "v7_b_uv_multiscale_1_3_5_v1",
            "experiment": "exp-b",
            "epochs": 100,
            "batch_size": 8,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "workers": 0,
            "output_dir": "runs/exp-b-5x5-parallel",
        }

    def _write_checkpoint(self, path):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        parameter = next(model.parameters())
        optimizer.state[parameter] = {
            "step": torch.tensor(1.),
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter),
        }
        torch.save({
            "architecture": self.config["architecture"],
            "experiment": "exp-b",
            "epoch": 5,
            "uv_model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": {},
            "world_size": 2,
            "global_batch_size": 8,
            "config": {k: v for k, v in self.config.items() if k != "workers"},
            "relation_validation": {"balanced_accuracy": 0.9},
            "validation": None,
        }, path)
        return model

    def test_restores_checkpoint_and_allows_workers_to_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            expected_model = self._write_checkpoint(path)
            model = nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            scaler = DummyScaler()

            checkpoint = restore_checkpoint(
                path, model, optimizer, scaler, self.config,
                "v7_b_uv_multiscale_1_3_5_v1", "exp-b", 2, 8,
                torch.device("cpu"))

            self.assertEqual(checkpoint["epoch"], 5)
            self.assertEqual(checkpoint["relation_validation"]["balanced_accuracy"], 0.9)
            for key, value in expected_model.state_dict().items():
                self.assertTrue(torch.equal(value, model.state_dict()[key]))
            self.assertTrue(optimizer.state)

    def test_rejects_training_config_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            self._write_checkpoint(path)
            config = dict(self.config, learning_rate=0.002)
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                restore_checkpoint(
                    path, nn.Linear(2, 1),
                    torch.optim.AdamW(nn.Linear(2, 1).parameters(), lr=0.001),
                    DummyScaler(), config,
                    "v7_b_uv_multiscale_1_3_5_v1", "exp-b", 2, 8,
                    torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
