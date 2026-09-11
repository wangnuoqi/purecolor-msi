from __future__ import annotations

from typing import Dict

import torch
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v6 import AuxiliaryDirectionHead
from twobranch_cc.models.pca_codebook_cc_v8 import FC4BaseBranch
from twobranch_cc.models.pca_codebook_cc_v9 import MSIStatistics


class PCACodebookColorConstancyV10(torch.nn.Module):
    def __init__(
        self,
        aux_hidden_features: int = 16,
        aux_layer_num: int = 2,
        hidden_features: int = 16,
        layer_num: int = 5,
        squeezenet_version: float = 1.1,
        confidence_weighted_pooling: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.base_branch = FC4BaseBranch(
            squeezenet_version=squeezenet_version,
            confidence_weighted_pooling=confidence_weighted_pooling,
        )
        self.ms_statistics = MSIStatistics(eps=eps)
        self.aux_head = AuxiliaryDirectionHead(
            in_features=36,
            hidden_features=hidden_features if hidden_features > 0 else aux_hidden_features,
            layer_num=layer_num if layer_num >= 0 else aux_layer_num,
            eps=eps,
        )

    def _build_valid_mask(self, rgb: torch.Tensor) -> torch.Tensor:
        bright_enough = rgb.mean(dim=1, keepdim=True) > 0.02
        unsaturated = torch.all(rgb < 0.98, dim=1, keepdim=True)
        return (bright_enough & unsaturated).to(dtype=rgb.dtype)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_mask = self._build_valid_mask(rgb)
        rgb_masked = rgb * input_mask
        white_point_base = self.base_branch(rgb_masked)
        ms_feature = self.ms_statistics(ms)
        white_point_aux, alpha = self.aux_head(ms_feature)
        white_point = F.normalize((1.0 - alpha) * white_point_base + alpha * white_point_aux, p=2, dim=1, eps=self.eps)
        return {
            "input_mask": input_mask,
            "rgb_masked": rgb_masked,
            "ms_feature": ms_feature,
            "white_point_base": white_point_base,
            "white_point_aux": white_point_aux,
            "alpha": alpha,
            "white_point": white_point,
        }
