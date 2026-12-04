"""V7 Exp-B relation model with parallel 1x1, 3x3 and 5x5 UV views."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v5" / "common"))
from uv_residual import UVResidualMLP


ARCHITECTURE = "v7_b_uv_multiscale_1_3_5_v1"


class MultiScaleUVEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, input_channels: int = 2):
        super().__init__()
        self.center = nn.Conv2d(input_channels, embedding_dim, 1)
        self.local = nn.Conv2d(input_channels, embedding_dim, 3, padding=1)
        self.context = nn.Conv2d(input_channels, embedding_dim, 5, padding=2)
        self.fuse = nn.Conv2d(embedding_dim * 3, embedding_dim, 1)
        self.activation = nn.ReLU()

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        views = (self.activation(self.center(uv)),
                 self.activation(self.local(uv)),
                 self.activation(self.context(uv)))
        return self.activation(self.fuse(torch.cat(views, dim=1)))


class ContextUVRelation(UVResidualMLP):
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64,
                 input_channels=2):
        super().__init__(embedding_dim, hidden, reference_count, input_channels)
        self.embedding = MultiScaleUVEmbedding(embedding_dim, input_channels)
