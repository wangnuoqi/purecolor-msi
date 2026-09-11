from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v4 import EPCCStatistics


class MSIChromaticityQuantilesV18(nn.Module):
    """Extract alignment-free global spectral-shape statistics from MSI."""

    def __init__(
        self,
        thresh_dark: float = 0.02,
        thresh_saturation: float = 0.98,
        input_max_value: float = 16383.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.thresh_dark = thresh_dark
        self.thresh_saturation = thresh_saturation
        self.input_max_value = input_max_value
        self.eps = eps

    def _normalize_input(self, ms: torch.Tensor) -> torch.Tensor:
        if torch.max(ms).detach() > 1.0:
            ms = ms / self.input_max_value
        return ms.clamp(0.0, 1.0)

    def forward(self, ms: torch.Tensor) -> torch.Tensor:
        if ms.ndim != 4 or ms.shape[1] != 9:
            raise ValueError(f"Expected MSI input shape (B, 9, H, W), got {tuple(ms.shape)}")

        ms = self._normalize_input(ms)
        valid_mask = (ms.mean(dim=1) > self.thresh_dark) & torch.all(
            ms < self.thresh_saturation, dim=1
        )
        flat_ms = ms.flatten(start_dim=2).transpose(1, 2)
        flat_valid = valid_mask.flatten(start_dim=1)
        fallback = torch.ones_like(flat_valid, dtype=torch.bool)
        flat_valid = torch.where(
            flat_valid.any(dim=1, keepdim=True), flat_valid, fallback
        )

        chromaticity = flat_ms / flat_ms.sum(dim=2, keepdim=True).clamp_min(self.eps)
        masked = chromaticity.masked_fill(~flat_valid.unsqueeze(2), float("nan"))
        quantiles = torch.nan_to_num(
            torch.nanquantile(masked, torch.tensor([0.1, 0.5, 0.9], device=ms.device), dim=1),
            nan=0.0,
        )
        low, median, high = quantiles.unbind(dim=0)
        spread = high - low
        return torch.cat([low, median, high, spread], dim=1)


class PCACodebookColorConstancyV18(nn.Module):
    """EPCC RGB statistics fused with alignment-free MSI distribution features."""

    def __init__(
        self,
        rgb_latent_features: int = 8,
        msi_latent_features: int = 8,
        fusion_hidden_features: int = 16,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.rgb_statistics = EPCCStatistics(eps=eps)
        self.msi_statistics = MSIChromaticityQuantilesV18(eps=eps)
        self.rgb_encoder = nn.Sequential(
            nn.Linear(16, rgb_latent_features),
            nn.LeakyReLU(),
        )
        self.msi_encoder = nn.Sequential(
            nn.Linear(36, msi_latent_features),
            nn.LeakyReLU(),
        )
        fusion_features = rgb_latent_features + msi_latent_features
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_features, fusion_hidden_features),
            nn.LeakyReLU(),
            nn.Linear(fusion_hidden_features, 3),
        )

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        rgb_feature = self.rgb_statistics(rgb)
        msi_feature = self.msi_statistics(ms)
        rgb_latent = self.rgb_encoder(rgb_feature)
        msi_latent = self.msi_encoder(msi_feature)
        fused_latent = torch.cat([rgb_latent, msi_latent], dim=1)
        white_point = F.normalize(
            F.softplus(self.fusion_head(fused_latent)) + self.eps,
            p=2,
            dim=1,
            eps=self.eps,
        )
        return {
            "rgb_feature": rgb_feature,
            "msi_feature": msi_feature,
            "rgb_latent": rgb_latent,
            "msi_latent": msi_latent,
            "fused_latent": fused_latent,
            "white_point": white_point,
        }
