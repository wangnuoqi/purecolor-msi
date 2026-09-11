from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc import PositiveRGBIllumNet
from twobranch_cc.models.pca_codebook_cc_v4 import EPCCStatistics
from twobranch_cc.models.pca_codebook_cc_v6 import AuxiliaryDirectionHead


class PCACodebookColorConstancyV7(nn.Module):
    def __init__(
        self,
        rgb_in_channels: int = 3,
        unet_base_channels: int = 32,
        aux_hidden_features: int = 16,
        aux_layer_num: int = 2,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.rgb_branch = PositiveRGBIllumNet(
            in_channels=rgb_in_channels,
            base_channels=unet_base_channels,
            out_channels=3,
            eps=eps,
        )
        self.rgb_statistics = EPCCStatistics(eps=eps)
        self.aux_head = AuxiliaryDirectionHead(
            in_features=16,
            hidden_features=aux_hidden_features,
            layer_num=aux_layer_num,
            eps=eps,
        )

    def _build_valid_mask(self, rgb: torch.Tensor) -> torch.Tensor:
        bright_enough = rgb.mean(dim=1, keepdim=True) > 0.02
        unsaturated = torch.all(rgb < 0.98, dim=1, keepdim=True)
        return (bright_enough & unsaturated).to(dtype=rgb.dtype)

    def _aggregate_base_white_point(self, local_illum_rgb: torch.Tensor) -> torch.Tensor:
        pooled = local_illum_rgb.sum(dim=(2, 3))
        return F.normalize(pooled, p=2, dim=1, eps=self.eps)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        del ms
        input_mask = self._build_valid_mask(rgb)
        rgb_masked = rgb * input_mask

        local_illum_rgb = self.rgb_branch(rgb_masked)
        white_point_base = self._aggregate_base_white_point(local_illum_rgb)

        aux_feature = self.rgb_statistics(rgb_masked)
        white_point_aux, alpha = self.aux_head(aux_feature)
        white_point = F.normalize((1.0 - alpha) * white_point_base + alpha * white_point_aux, p=2, dim=1, eps=self.eps)

        return {
            "input_mask": input_mask,
            "rgb_masked": rgb_masked,
            "local_illum_rgb": local_illum_rgb,
            "aux_feature": aux_feature,
            "white_point_base": white_point_base,
            "white_point_aux": white_point_aux,
            "alpha": alpha,
            "white_point": white_point,
        }
