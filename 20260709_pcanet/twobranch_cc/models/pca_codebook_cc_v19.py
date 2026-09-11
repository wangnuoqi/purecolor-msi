from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F


class MSIPointCloudEncoderV19(nn.Module):
    """Encode an MSI image as an unordered set of spectral points."""

    def __init__(
        self,
        point_count: int = 1024,
        hidden_features: int = 16,
        input_max_value: float = 16383.0,
        thresh_dark: float = 0.02,
        thresh_saturation: float = 0.98,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.point_count = point_count
        self.input_max_value = input_max_value
        self.thresh_dark = thresh_dark
        self.thresh_saturation = thresh_saturation
        self.eps = eps
        self.point_mlp = nn.Sequential(
            nn.Linear(10, hidden_features),
            nn.LeakyReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.LeakyReLU(),
        )

    def _normalize_input(self, ms: torch.Tensor) -> torch.Tensor:
        if torch.max(ms).detach() > 1.0:
            ms = ms / self.input_max_value
        return ms.clamp(0.0, 1.0)

    def _select_points(self, ms: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = ms.shape
        flat_ms = ms.flatten(start_dim=2).transpose(1, 2)
        valid = (flat_ms.mean(dim=2) > self.thresh_dark) & torch.all(
            flat_ms < self.thresh_saturation, dim=2
        )
        selected = []
        for batch_index in range(batch_size):
            points = flat_ms[batch_index][valid[batch_index]]
            if points.numel() == 0:
                points = flat_ms[batch_index]
            chromaticity = points / points.sum(dim=1, keepdim=True).clamp_min(self.eps)
            intensity = points.sum(dim=1).clamp_min(self.eps)
            point_features = torch.cat([chromaticity, intensity.log().unsqueeze(1)], dim=1)
            order = torch.argsort(intensity)
            point_features = point_features[order]
            if point_features.shape[0] >= self.point_count:
                positions = torch.linspace(
                    0,
                    point_features.shape[0] - 1,
                    self.point_count,
                    device=ms.device,
                ).long()
                point_features = point_features[positions]
            else:
                pad_index = torch.linspace(
                    0,
                    point_features.shape[0] - 1,
                    self.point_count - point_features.shape[0],
                    device=ms.device,
                ).long()
                point_features = torch.cat([point_features, point_features[pad_index]], dim=0)
            selected.append(point_features)
        return torch.stack(selected, dim=0)

    def forward(self, ms: torch.Tensor) -> torch.Tensor:
        if ms.ndim != 4 or ms.shape[1] != 9:
            raise ValueError(f"Expected MSI input shape (B, 9, H, W), got {tuple(ms.shape)}")
        points = self._select_points(self._normalize_input(ms))
        encoded = self.point_mlp(points)
        return torch.cat([encoded.mean(dim=1), encoded.amax(dim=1)], dim=1)


class MSIWhitePointV19(nn.Module):
    """MSI-only white-point estimator for measuring MSI information content."""

    def __init__(
        self,
        point_count: int = 1024,
        point_hidden_features: int = 16,
        head_hidden_features: int = 16,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.encoder = MSIPointCloudEncoderV19(
            point_count=point_count,
            hidden_features=point_hidden_features,
            eps=eps,
        )
        self.head = nn.Sequential(
            nn.Linear(point_hidden_features * 2, head_hidden_features),
            nn.LeakyReLU(),
            nn.Linear(head_hidden_features, 3),
        )

    def forward(self, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        msi_feature = self.encoder(ms)
        white_point = F.normalize(
            F.softplus(self.head(msi_feature)) + self.eps,
            p=2,
            dim=1,
            eps=self.eps,
        )
        return {
            "msi_feature": msi_feature,
            "white_point": white_point,
        }
