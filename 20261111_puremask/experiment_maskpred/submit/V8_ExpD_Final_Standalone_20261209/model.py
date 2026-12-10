"""Self-contained V8 Exp-D learned-gate model definition."""

import torch
from torch import nn


class UVResidualMLP(nn.Module):
    def __init__(self, embedding_dim=8, hidden=32, input_channels=2):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Conv2d(input_channels, embedding_dim, kernel_size=1),
            nn.ReLU(),
        )
        self.pair = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def pair_logits(self, query, reference):
        query, reference = torch.broadcast_tensors(query, reference)
        pair_features = torch.cat(
            (
                (query - reference).abs(),
                query * reference,
                (query + reference) * 0.5,
            ),
            dim=-1,
        )
        return self.pair(pair_features).squeeze(-1)


class MultiScaleUVEmbedding(nn.Module):
    def __init__(self, embedding_dim, input_channels=2):
        super().__init__()
        self.center = nn.Sequential(
            nn.Conv2d(input_channels, embedding_dim, kernel_size=1),
            nn.ReLU(),
        )
        self.local = nn.Sequential(
            nn.Conv2d(input_channels, embedding_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 2, embedding_dim, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, uv):
        return self.fuse(torch.cat((self.center(uv), self.local(uv)), dim=1))


class ContextUVRelation(UVResidualMLP):
    def __init__(self, embedding_dim=8, hidden=32, input_channels=2):
        super().__init__(embedding_dim, hidden, input_channels)
        self.embedding = MultiScaleUVEmbedding(embedding_dim, input_channels)


class UVRelation(UVResidualMLP):
    pass


class FrozenGateRelation(nn.Module):
    """V8 Exp-D B/C relation branches with a pairwise learned gate."""

    def __init__(self, embedding_dim=8, hidden=32):
        super().__init__()
        self.b_branch = ContextUVRelation(embedding_dim, hidden)
        self.c_branch = UVRelation(embedding_dim, hidden)
        self.gate = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def load_checkpoint(self, checkpoint):
        self.load_state_dict(checkpoint["uv_model"], strict=True)


def srgb_to_uv(rgb):
    """Convert NCHW float sRGB in [0, 1] to log-chromaticity UV."""
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055).clamp_min(0).pow(2.4),
    )
    log_rgb = (linear + 1e-9).log()
    uv = torch.cat(
        (log_rgb[:, :1] - log_rgb[:, 1:2],
         log_rgb[:, 2:3] - log_rgb[:, 1:2]),
        dim=1,
    )
    return uv.masked_fill(~torch.isfinite(uv), 0)
