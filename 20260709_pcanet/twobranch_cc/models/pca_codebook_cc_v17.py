from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v12 import RGBEPCCBaseBranch, ResidualCorrectionHead
from twobranch_cc.models.pca_codebook_cc_v14 import PCACodebookColorConstancyV14


class PCACodebookColorConstancyV17(nn.Module):
    def __init__(
        self,
        epcc_hidden_features: int = 16,
        epcc_layer_num: int = 5,
        v14_grid_size: Tuple[int, int] = (8, 8),
        v14_hidden_channels: int = 32,
        v14_blur_sigma: float = 1.0,
        residual_hidden_features: int = 16,
        residual_layer_num: int = 5,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.base_branch = RGBEPCCBaseBranch(
            epcc_hidden_features=epcc_hidden_features,
            epcc_layer_num=epcc_layer_num,
            eps=eps,
        )
        self.v14_branch = PCACodebookColorConstancyV14(
            grid_size=v14_grid_size,
            hidden_channels=v14_hidden_channels,
            blur_sigma=v14_blur_sigma,
            eps=eps,
        )
        self.residual_head = ResidualCorrectionHead(
            in_features=3 + 3,
            hidden_features=residual_hidden_features,
            layer_num=residual_layer_num,
            eps=eps,
        )

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        base_outputs = self.base_branch(rgb)
        white_point_base = base_outputs["white_point_base"]
        v14_outputs = self.v14_branch(ms=ms)
        v14_white_point = v14_outputs["white_point"]
        residual_input = torch.cat([v14_white_point, white_point_base], dim=1)
        delta_wp = self.residual_head(residual_input)
        white_point = F.normalize(white_point_base + delta_wp, p=2, dim=1, eps=self.eps)
        return {
            "rgb_feature": base_outputs["rgb_feature"],
            "white_point_base": white_point_base,
            "v14_gradient_feature": v14_outputs["gradient_feature"],
            "v14_patch_illumination": v14_outputs["patch_illumination"],
            "v14_patch_confidence": v14_outputs["patch_confidence"],
            "v14_white_point": v14_white_point,
            "delta_wp": delta_wp,
            "white_point": white_point,
        }
