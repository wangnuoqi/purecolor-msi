from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v14 import MSIGradientCovarianceV14


class MSIGradientCovarianceV16(MSIGradientCovarianceV14):
    pass


class PCACodebookColorConstancyV16(nn.Module):
    def __init__(
        self,
        ms_in_channels: int = 9,
        grid_size: Tuple[int, int] = (16, 16),
        hidden_channels: int = 32,
        blur_sigma: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.gradient_statistics = MSIGradientCovarianceV16(
            ms_in_channels=ms_in_channels,
            grid_size=grid_size,
            blur_sigma=blur_sigma,
            eps=eps,
        )
        self.feature_net = nn.Sequential(
            nn.Conv2d(45, hidden_channels, kernel_size=1, padding=0),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, padding=0),
            nn.LeakyReLU(inplace=True),
        )
        self.patch_illumination = nn.Conv2d(hidden_channels, 3, kernel_size=1)
        self.patch_confidence = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, ms: torch.Tensor, rgb: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        del rgb
        gradient_feature = self.gradient_statistics(ms)
        hidden = self.feature_net(gradient_feature)
        patch_illumination = F.normalize(
            F.softplus(self.patch_illumination(hidden)) + self.eps,
            p=2,
            dim=1,
            eps=self.eps,
        )
        patch_confidence = F.softplus(self.patch_confidence(hidden))
        patch_confidence = patch_confidence / patch_confidence.sum(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        white_point = (patch_illumination * patch_confidence).sum(dim=(2, 3))
        white_point = F.normalize(white_point, p=2, dim=1, eps=self.eps)
        return {
            "gradient_feature": gradient_feature,
            "patch_illumination": patch_illumination,
            "patch_confidence": patch_confidence,
            "white_point": white_point,
        }
