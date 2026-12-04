"""Learned relation fusion of the selected V6 B and V7 C branches."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
EXPERIMENT = V7.parent
V5 = EXPERIMENT / "v5"
V6_B_MODEL = EXPERIMENT / "v6/exp_b/model.py"
for path in (V5 / "common", V7):
    import sys
    sys.path.insert(0, str(path))

_b_spec = importlib.util.spec_from_file_location("v6_exp_b_model", V6_B_MODEL)
_b_module = importlib.util.module_from_spec(_b_spec)
_b_spec.loader.exec_module(_b_module)
from exp_c.model import UVRelation as V7CRelation

V6_B_ARCHITECTURE = _b_module.ARCHITECTURE
ARCHITECTURE = "v7_d_v6b_v7c_learned_relation_fusion_v1"


class DualBranchRelation(nn.Module):
    """Preserve branch predictions and learn a joint per-pixel embedding."""

    def __init__(self, embedding_dim: int = 8, hidden: int = 32,
                 reference_count: int = 64):
        super().__init__()
        self.b_branch = _b_module.ContextUVRelation(
            embedding_dim, hidden, reference_count)
        self.c_branch = V7CRelation(embedding_dim, hidden, reference_count)
        self.fusion_embedding = nn.Sequential(
            nn.Conv2d(embedding_dim * 2, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, embedding_dim, 1), nn.ReLU())
        self.fusion_pair = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def fused_pair_logits(self, query, reference):
        query, reference = torch.broadcast_tensors(query, reference)
        pair_features = torch.cat(((query - reference).abs(),
                                   query * reference,
                                   (query + reference) * .5), dim=-1)
        return self.fusion_pair(pair_features).squeeze(-1)

    def forward(self, inputs, reference_indices, reference_valid=None):
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
            raise ValueError("Expected (raw_uv, bilateral_uv) inputs")
        raw_uv, bilateral_uv = inputs
        if raw_uv.shape != bilateral_uv.shape:
            raise ValueError("Raw and bilateral UV feature tensors must match")
        b_embedding = self.b_branch.embedding(raw_uv)
        c_embedding = self.c_branch.embedding(bilateral_uv)
        fused_embedding = self.fusion_embedding(
            torch.cat((b_embedding, c_embedding), dim=1))
        n, _, height, width = raw_uv.shape
        count = height * width
        b_flat = b_embedding.flatten(2).transpose(1, 2)
        c_flat = c_embedding.flatten(2).transpose(1, 2)
        fused_flat = fused_embedding.flatten(2).transpose(1, 2)
        if reference_indices.ndim == 1:
            reference_indices = reference_indices[None].expand(n, -1)
        reference_indices = reference_indices.to(device=raw_uv.device,
                                                 dtype=torch.long)
        gather_index_b = reference_indices[..., None].expand(-1, -1, b_flat.shape[-1])
        gather_index_c = reference_indices[..., None].expand(-1, -1, c_flat.shape[-1])
        b_refs = b_flat.gather(1, gather_index_b)
        c_refs = c_flat.gather(1, gather_index_c)
        fused_refs = fused_flat.gather(1, gather_index_b)
        b_logits = self.b_branch.pair_logits(b_flat[:, :, None],
                                             b_refs[:, None, :])
        c_logits = self.c_branch.pair_logits(c_flat[:, :, None],
                                             c_refs[:, None, :])
        fused = self.fused_pair_logits(fused_flat[:, :, None],
                                       fused_refs[:, None, :])
        shape = (n, height, width, reference_indices.shape[1])
        return {
            "b_relation_logits": b_logits.reshape(shape),
            "c_relation_logits": c_logits.reshape(shape),
            "fused_relation_logits": fused.reshape(shape),
            "relation_logits": fused.reshape(shape),
            "reference_indices": reference_indices,
            "reference_valid": reference_valid,
        }

    def load_pretrained_branches(self, b_checkpoint: dict, c_checkpoint: dict):
        self.b_branch.load_state_dict(b_checkpoint["uv_model"])
        self.c_branch.load_state_dict(c_checkpoint["uv_model"])
