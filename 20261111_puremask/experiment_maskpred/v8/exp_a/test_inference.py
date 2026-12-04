from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class InferenceTest(unittest.TestCase):
    def test_inference_accepts_exp_c_learned_gate_checkpoint(self):
        import infer_exp_a

        self.assertTrue(hasattr(infer_exp_a, "validate_checkpoint_metadata"))
        infer_exp_a.validate_checkpoint_metadata({
            "architecture": "v8_a_v6b_v7c_frozen_learned_gate_v1",
            "experiment": "exp-c-gate",
        })

    def test_inference_accepts_migrated_exp_d_learned_gate_checkpoint(self):
        import infer_exp_a

        infer_exp_a.validate_checkpoint_metadata({
            "architecture": "v8_a_v6b_v7c_frozen_learned_gate_v1",
            "experiment": "exp-d-gate",
        })

    def test_display_paths_match_original_and_renumbered_jpg_names(self):
        import infer_exp_a

        with TemporaryDirectory() as temporary_directory:
            display_dir = Path(temporary_directory)
            first_jpg = display_dir / "000001_IMG20251226153114.jpg"
            second_jpg = display_dir / "000307_IMG20251229150659.jpg"
            first_jpg.touch()
            second_jpg.touch()
            inputs = [
                Path("000001_IMG20251226153114.png"),
                Path("000001_IMG20251229150659.png"),
            ]

            self.assertTrue(hasattr(infer_exp_a, "resolve_display_paths"))
            actual = infer_exp_a.resolve_display_paths(inputs, display_dir)

        self.assertEqual(actual, [first_jpg, second_jpg])

    def test_full_image_inference_returns_both_branches_and_gate(self):
        from infer_exp_a import infer_groups
        from model import FrozenGateRelation

        model = FrozenGateRelation().eval()
        raw = np.random.default_rng(12).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        groups = infer_groups(model, raw, torch.device("cpu"), chunk=16, threshold=.5)

        self.assertEqual(set(groups), {"b", "c", "fused"})
        self.assertTrue(all(group.shape == (8, 9) for group in groups.values()))

    def test_fused_only_inference_returns_only_the_learned_gate_map(self):
        from infer_exp_a import infer_groups
        from model import FrozenGateRelation

        model = FrozenGateRelation().eval()
        raw = np.random.default_rng(31).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        groups = infer_groups(model, raw, torch.device("cpu"), 16, .5,
                              fused_only=True)

        self.assertEqual(set(groups), {"fused"})
        self.assertEqual(groups["fused"].shape, (8, 9))

    def test_fused_only_comparison_has_only_input_and_gate_panels(self):
        from infer_exp_a import render_comparison

        display = np.zeros((8, 9, 3), dtype=np.uint8)
        regions = {"fused": np.ones((8, 9), dtype=np.int32)}
        comparison = render_comparison(display, regions, scale=2, fused_only=True)

        self.assertEqual(comparison.size, (9 * 2 * 2, 8 * 2 + 26))

    def test_parallel_clustering_matches_serial_groups(self):
        from infer_exp_a import infer_groups
        from model import FrozenGateRelation

        model = FrozenGateRelation().eval()
        raw = np.random.default_rng(21).integers(0, 256, (8, 9, 3), dtype=np.uint8)
        expected = infer_groups(model, raw, torch.device("cpu"), 16, .5)
        with ThreadPoolExecutor(max_workers=2) as executor:
            future = infer_groups(model, raw, torch.device("cpu"), 16, .5,
                                  cluster_executor=executor)
            actual = future.result()

        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])


if __name__ == "__main__":
    unittest.main()
