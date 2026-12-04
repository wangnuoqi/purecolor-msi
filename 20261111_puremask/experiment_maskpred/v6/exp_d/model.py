"""Exp-B's 1x1+3x3 relation model with UV and linear luminance input."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp_b.model import ContextUVRelation

ARCHITECTURE = "v6_d_uv_luminance_1x1_3x3_v1"


class ContextUVLuminanceRelation(ContextUVRelation):
    def __init__(self, embedding_dim=8, hidden=32, reference_count=64):
        super().__init__(embedding_dim, hidden, reference_count, input_channels=3)
