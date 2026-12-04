"""Learned pairwise gating over frozen V6 B and V7 C relation models."""
from __future__ import annotations

import torch
from torch import nn
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
if str(V7) not in sys.path:
    sys.path.insert(0, str(V7))
from exp_d.model import DualBranchRelation

ARCHITECTURE = "v7_e_v6b_v7c_frozen_learned_gate_v1"


class FrozenGateRelation(nn.Module):
    """Freeze both pretrained models and learn per-pair B/C relation weights."""

    def __init__(self, embedding_dim=8, hidden=32, reference_count=64):
        super().__init__()
        pretrained_structure = DualBranchRelation(embedding_dim, hidden, reference_count)
        self.b_branch = pretrained_structure.b_branch
        self.c_branch = pretrained_structure.c_branch
        self.gate = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        for parameter in self.b_branch.parameters():
            parameter.requires_grad_(False)
        for parameter in self.c_branch.parameters():
            parameter.requires_grad_(False)

    def forward(self, inputs, reference_indices, reference_valid=None):
        with torch.no_grad():
            raw_uv, bilateral_uv = inputs
            b_embedding = self.b_branch.embedding(raw_uv)
            c_embedding = self.c_branch.embedding(bilateral_uv)
            n, _, height, width = raw_uv.shape
            if reference_indices.ndim == 1:
                reference_indices = reference_indices[None].expand(n, -1)
            reference_indices = reference_indices.to(device=raw_uv.device,
                                                     dtype=torch.long)
            b_flat = b_embedding.flatten(2).transpose(1, 2)
            c_flat = c_embedding.flatten(2).transpose(1, 2)
            b_refs = b_flat.gather(1, reference_indices[..., None].expand(-1, -1, b_flat.shape[-1]))
            c_refs = c_flat.gather(1, reference_indices[..., None].expand(-1, -1, c_flat.shape[-1]))
            b_logits = self.b_branch.pair_logits(b_flat[:, :, None], b_refs[:, None, :])
            c_logits = self.c_branch.pair_logits(c_flat[:, :, None], c_refs[:, None, :])
            branch_logits = torch.stack((b_logits, c_logits), dim=-1)
        weights = self.gate(branch_logits).softmax(dim=-1)
        fused_logits = (weights * branch_logits).sum(dim=-1)
        n, height, width = raw_uv.shape[0], raw_uv.shape[-2], raw_uv.shape[-1]
        output_shape = (n, height, width, reference_indices.shape[1])
        return {"b_relation_logits": branch_logits[..., 0].reshape(output_shape),
                "c_relation_logits": branch_logits[..., 1].reshape(output_shape),
                "fused_relation_logits": fused_logits.reshape(output_shape),
                "relation_logits": fused_logits.reshape(output_shape),
                "gate_weights": weights.reshape(*output_shape, 2),
                "reference_indices": reference_indices,
                "reference_valid": reference_valid}

    def load_pretrained_branches(self, b_checkpoint, c_checkpoint):
        self.b_branch.load_state_dict(b_checkpoint["uv_model"])
        self.c_branch.load_state_dict(c_checkpoint["uv_model"])
