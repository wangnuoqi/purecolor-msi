"""V7 Exp-C relation model with only a 1x1 UV embedding branch."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v5" / "common"))
from uv_residual import UVResidualMLP


ARCHITECTURE = "v7_c_uv_1x1_bilateral_v1"


class UVRelation(UVResidualMLP):
    """Baseline per-pixel UV embedding with the unchanged pair relation head."""

    pass
