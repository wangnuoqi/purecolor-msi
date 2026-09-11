from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v4 import EPCCFeatureMLP, EPCCStatistics
from twobranch_cc.models.pca_codebook_cc_v9 import MSIStatistics


class ResidualCorrectionHead(nn.Module):
    def __init__(self, in_features: int = 39, hidden_features: int = 16, layer_num: int = 5, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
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


class RGBEPCCBaseBranch(nn.Module):
    def __init__(self, epcc_hidden_features: int = 16, epcc_layer_num: int = 5, eps: float = 1e-6):
        super().__init__()
        self.rgb_statistics = EPCCStatistics(eps=eps)
        self.rgb_mlp = EPCCFeatureMLP(
            in_features=16,
            hidden_features=epcc_hidden_features,
            layer_num=epcc_layer_num,
            eps=eps,
        )

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        rgb_feature = self.rgb_statistics(rgb)
        white_point_base = self.rgb_mlp(rgb_feature)
        return {
            "rgb_feature": rgb_feature,
            "white_point_base": white_point_base,
        }


class PCACodebookColorConstancyV12(nn.Module):
    def __init__(
        self,
        epcc_hidden_features: int = 16,
        epcc_layer_num: int = 5,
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
        self.ms_statistics = MSIStatistics(eps=eps)
        self.residual_head = ResidualCorrectionHead(
            in_features=36 + 3,
            hidden_features=residual_hidden_features,
            layer_num=residual_layer_num,
            eps=eps,
        )

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        base_outputs = self.base_branch(rgb)
        white_point_base = base_outputs["white_point_base"]
        rgb_feature = base_outputs["rgb_feature"]
        ms_feature = self.ms_statistics(ms)
        residual_input = torch.cat([ms_feature, white_point_base], dim=1)
        delta_wp = self.residual_head(residual_input)
        white_point = F.normalize(white_point_base + delta_wp, p=2, dim=1, eps=self.eps)
        return {
            "rgb_feature": rgb_feature,
            "ms_feature": ms_feature,
            "white_point_base": white_point_base,
            "delta_wp": delta_wp,
            "white_point": white_point,
        }
