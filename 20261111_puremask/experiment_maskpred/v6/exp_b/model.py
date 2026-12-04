"""V5 Exp-D relation head with parallel pixel and local UV views."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v5" / "common"))
from uv_residual import UVResidualMLP

ARCHITECTURE = "v6_b_uv_multiscale_1_3_v3"


class MultiScaleUVEmbedding(nn.Module):
    def __init__(self, embedding_dim, input_channels=2):
        super().__init__()
        self.center = nn.Sequential(nn.Conv2d(input_channels, embedding_dim, 1), nn.ReLU())
        self.local = nn.Sequential(nn.Conv2d(input_channels, embedding_dim, 3, padding=1), nn.ReLU())
        self.fuse = nn.Sequential(nn.Conv2d(embedding_dim * 2, embedding_dim, 1), nn.ReLU())

    def forward(self, uv):
        views = (self.center(uv), self.local(uv))
        return self.fuse(torch.cat(views, dim=1))


class ContextUVRelation(UVResidualMLP):
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64,
                 input_channels=2):
        super().__init__(embedding_dim, hidden, reference_count, input_channels)
        self.embedding = MultiScaleUVEmbedding(embedding_dim, input_channels)
