"""Exp-C relation model using only a 3x3 UV and luminance neighborhood."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v5" / "common"))
from uv_residual import UVResidualMLP
from torch import nn

ARCHITECTURE = "v6_c_uv_luminance_3x3_only_v1"


class UVLuminanceRelation(UVResidualMLP):
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64):
        super().__init__(embedding_dim, hidden, reference_count, input_channels=3)
        self.embedding = nn.Sequential(
            nn.Conv2d(3, embedding_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
