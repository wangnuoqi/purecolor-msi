from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from test_pcanet_rgb16minmax import _strip_module_prefix, build_config, resolve_checkpoint_path
from train_pcanet_rgb16minmax import TrainingConfig


class TestPCANetRGB16MinMaxInferenceHelpers(unittest.TestCase):
    def test_strip_module_prefix_removes_parallel_prefix(self) -> None:
        state_dict = {
            "module.linear.weight": torch.ones(2, 3),
            "module.linear.bias": torch.zeros(2),
            "plain": torch.tensor(1.0),
        }

        stripped = _strip_module_prefix(state_dict)

        self.assertIn("linear.weight", stripped)
        self.assertIn("linear.bias", stripped)
        self.assertIn("plain", stripped)
        self.assertNotIn("module.linear.weight", stripped)

    def test_resolve_checkpoint_prefers_task_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "models" / "pcanetrgb16minmax"
            model_dir.mkdir(parents=True)
            checkpoint = model_dir / "pcanetrgb16minmax_best.pth"
            checkpoint.write_bytes(b"test")

            config = TrainingConfig(
                experiment_root=str(root),
                task_name="pcanetrgb16minmax",
            )

            resolved = resolve_checkpoint_path(config, checkpoint_override=None)

            self.assertEqual(resolved, checkpoint)

    def test_build_config_parses_gpu_ids(self) -> None:
        class _Args:
            rgb_dir = "rgb"
            ms_dir = "ms"
            wp_dir = "wp"
            split_txt = "test.txt"
            experiment_root = "exp"
            task_name = "task"
            batch_size = 8
            num_workers = 0
            device = "cuda:0"
            gpu_ids = "0,1,2,3"
            seed = 42
            patch_size = 32
            codebook_size = 16
            basis_rank = 4
            hidden_channels = 32
            unet_base_channels = 32
            lambda_ms_recon = 1.0
            lambda_rgb_recon = 0.2
            lambda_cross = 0.5
            lambda_vq = 0.1

        config = build_config(_Args())

        self.assertEqual(tuple(config.gpu_ids), (0, 1, 2, 3))


if __name__ == "__main__":
    unittest.main()
