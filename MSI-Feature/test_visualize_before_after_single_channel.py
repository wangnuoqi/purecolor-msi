#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/visualize_before_after_single_channel.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location(
        "visualize_before_after_single_channel", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class VisualizeBeforeAfterSingleChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_render_pair_saves_nonempty_png(self):
        before = np.arange(4 * 5 * 9, dtype=np.uint16).reshape(4, 5, 9)
        after = before.copy()
        after[..., 4] = np.clip(after[..., 4] + 7, 0, np.iinfo(np.uint16).max)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            before_dir = tmp_path / "before"
            after_dir = tmp_path / "after"
            before_dir.mkdir()
            after_dir.mkdir()
            np.save(before_dir / "sample.npy", before)
            np.save(after_dir / "sample.npy", after)

            out_path = tmp_path / "out.png"
            self.mod.render_pair_from_paths(
                before_path=before_dir / "sample.npy",
                after_path=after_dir / "sample.npy",
                channel=4,
                output_path=out_path,
            )

            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

    def test_compute_diff_limit_is_symmetric(self):
        diff = np.asarray([[0.0, 2.0], [-5.0, 1.0]], dtype=np.float64)
        limit = self.mod.compute_diff_limit(diff)
        self.assertEqual(limit, 5.0)


if __name__ == "__main__":
    unittest.main()
