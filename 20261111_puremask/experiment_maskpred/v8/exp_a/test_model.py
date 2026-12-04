from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class LearnedGateModelTest(unittest.TestCase):
    def test_branch_and_gate_accept_uv_features_from_reference_rgb_means(self):
        from model import FrozenGateRelation, UVRelation

        uv = torch.rand(1, 2, 3, 4)
        references = torch.tensor([[0, 7]])
        reference_uv = torch.tensor([[[0.1, -0.2], [0.6, 0.3]]])
        branch = UVRelation(embedding_dim=4, hidden=8).eval()
        branch_logits = branch(uv, references, reference_uv=reference_uv)
        self.assertEqual(tuple(branch_logits.shape), (1, 3, 4, 2))

        gate = FrozenGateRelation(embedding_dim=4, hidden=8).eval()
        result = gate((uv, uv), references, reference_uv_views=(reference_uv, reference_uv))
        self.assertEqual(tuple(result["fused_relation_logits"].shape), (1, 3, 4, 2))

    def test_instance_references_use_centroid_nearest_pixel_and_masked_rgb_means(self):
        from model import sample_instance_references

        ids = torch.tensor([
            [[1, 1, 4, 2, 2],
             [1, 4, 4, 2, 2],
             [4, 4, 4, 2, 2],
             [3, 3, 3, 3, 3],
             [3, 3, 3, 3, 3]],
        ])
        rgb = torch.full((1, 3, 5, 5), 0.2)
        rgb[:, :, :, 3:] = 0.8
        rgb[:, :, 3:, :] = 0.6
        rgb[0, :, 0, 2] = 1.0

        indices, valid, (means,) = sample_instance_references(ids, rgb)

        self.assertEqual(indices.tolist(), [[0, 8, 17, 6]])
        self.assertEqual(valid.tolist(), [[True, True, True, True]])
        torch.testing.assert_close(means[0, 0], torch.tensor([0.2, 0.2, 0.2]))
        torch.testing.assert_close(means[0, 1], torch.tensor([0.8, 0.8, 0.8]))
        torch.testing.assert_close(means[0, 2], torch.tensor([0.6, 0.6, 0.6]))

    def test_instance_reference_patch_clips_at_image_edge_and_handles_single_pixel(self):
        from model import sample_instance_references

        ids = torch.tensor([
            [[1, 1, 3],
             [1, 3, 3],
             [3, 3, 2]],
        ])
        rgb = torch.arange(27, dtype=torch.float32).reshape(1, 3, 3, 3) / 27

        indices, valid, (means,) = sample_instance_references(ids, rgb)

        self.assertEqual(indices.tolist(), [[0, 8, 4]])
        self.assertEqual(valid.tolist(), [[True, True, True]])
        expected_edge_mean = rgb[0, :, :2, :2][:, torch.tensor([[True, True], [True, False]])].mean(-1)
        torch.testing.assert_close(means[0, 0], expected_edge_mean)
        torch.testing.assert_close(means[0, 1], rgb[0, :, 2, 2])

    def test_instance_references_pad_variable_instance_counts_and_support_two_views(self):
        from model import sample_instance_references

        ids = torch.tensor([
            [[1, 1], [1, 1]],
            [[1, 1], [2, 2]],
        ])
        raw = torch.stack((torch.full((3, 2, 2), 0.25),
                           torch.full((3, 2, 2), 0.5)))
        filtered = torch.stack((torch.full((3, 2, 2), 0.75),
                                torch.full((3, 2, 2), 1.0)))

        indices, valid, (raw_means, filtered_means) = sample_instance_references(
            ids, raw, filtered)

        self.assertEqual(indices.shape, (2, 2))
        self.assertEqual(valid.tolist(), [[True, False], [True, True]])
        torch.testing.assert_close(raw_means[0, 0], torch.full((3,), 0.25))
        torch.testing.assert_close(filtered_means[0, 0], torch.full((3,), 0.75))
        torch.testing.assert_close(raw_means[1, 1], torch.full((3,), 0.5))
        torch.testing.assert_close(filtered_means[1, 1], torch.full((3,), 1.0))

    def test_selected_v6_and_v7_branch_checkpoints_load_strictly(self):
        from model import FrozenGateRelation, load_branch_checkpoints

        experiment_root = ROOT.parents[1]
        b_path = experiment_root / "v6/exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt"
        c_path = experiment_root / "v7/exp_c/runs/exp-c-1x1-bilateral-workers8/best.pt"
        b, c = load_branch_checkpoints(b_path, c_path, map_location="cpu")
        model = FrozenGateRelation()
        model.load_pretrained_branches(b, c)

        self.assertEqual(b["epoch"], 50)
        self.assertEqual(c["epoch"], 98)
        self.assertFalse(any(parameter.requires_grad for parameter in model.b_branch.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in model.c_branch.parameters()))

    def test_learned_gate_returns_three_relation_views_and_trains_only_gate(self):
        from model import FrozenGateRelation

        model = FrozenGateRelation(embedding_dim=8, hidden=32)
        raw = torch.rand(2, 2, 7, 9)
        bilateral = torch.rand(2, 2, 7, 9)
        references = torch.tensor([[0, 1], [2, 3]])
        output = model((raw, bilateral), references)

        self.assertEqual(tuple(output["fused_relation_logits"].shape), (2, 7, 9, 2))
        self.assertEqual(tuple(output["gate_weights"].shape), (2, 7, 9, 2, 2))
        torch.testing.assert_close(output["gate_weights"].sum(-1),
                                   torch.ones(2, 7, 9, 2))
        output["fused_relation_logits"].sum().backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.b_branch.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.c_branch.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in model.gate.parameters()))

    def test_retrained_exp_b_branch_checkpoints_load_as_frozen_gate_inputs(self):
        from model import FrozenGateRelation, load_branch_checkpoints

        root = ROOT.parent / "exp_b/runs"
        b, c = load_branch_checkpoints(
            root / "exp-b-b-norm-srgb/best.pt",
            root / "exp-b-c-fresh/best.pt", retrained=True)
        model = FrozenGateRelation()
        model.load_pretrained_branches(b, c)

        self.assertEqual(b["experiment"], "exp-a-b")
        self.assertEqual(c["experiment"], "exp-a-c")
        self.assertFalse(any(p.requires_grad for p in model.b_branch.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.c_branch.parameters()))


if __name__ == "__main__":
    unittest.main()
