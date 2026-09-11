from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v8 import PCACodebookColorConstancyV8
from twobranch_cc.models.pca_codebook_cc_v9 import MSIStatistics


class ResidualCorrectionHead(nn.Module):
    def __init__(self, in_features: int = 39, hidden_features: int = 16, layer_num: int = 5):
        super().__init__()
        self.first_layer = nn.Sequential(nn.Linear(in_features, hidden_features), nn.LeakyReLU())
        self.hidden_layer = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_features, hidden_features), nn.LeakyReLU()) for _ in range(layer_num)]
        )
        self.last_layer = nn.Linear(hidden_features, 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.first_layer(features)
        for layer in self.hidden_layer:
            x = x + layer(x)
        return self.last_layer(x)


class PCACodebookColorConstancyV11(nn.Module):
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
        self.v8_branch = PCACodebookColorConstancyV8(
            aux_hidden_features=aux_hidden_features,
            aux_layer_num=aux_layer_num,
            squeezenet_version=squeezenet_version,
            confidence_weighted_pooling=confidence_weighted_pooling,
            eps=eps,
        )
        self.ms_statistics = MSIStatistics(eps=eps)
        self.residual_head = ResidualCorrectionHead(
            in_features=36 + 3,
            hidden_features=hidden_features,
            layer_num=layer_num,
        )

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        v8_outputs = self.v8_branch(rgb=rgb)
        white_point_base = v8_outputs["white_point"]
        ms_feature = self.ms_statistics(ms)
        residual_input = torch.cat([ms_feature, white_point_base], dim=1)
        delta_wp = self.residual_head(residual_input)
        white_point = F.normalize(white_point_base + delta_wp, p=2, dim=1, eps=self.eps)
        return {
            "input_mask": v8_outputs["input_mask"],
            "rgb_masked": v8_outputs["rgb_masked"],
            "v8_aux_feature": v8_outputs["aux_feature"],
            "v8_white_point_base_rgb": v8_outputs["white_point_base"],
            "v8_white_point_aux": v8_outputs["white_point_aux"],
            "v8_alpha": v8_outputs["alpha"],
            "white_point_base": white_point_base,
            "ms_feature": ms_feature,
            "delta_wp": delta_wp,
            "white_point": white_point,
        }
