from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F


class MSIStatisticsV13(nn.Module):
    """EPCC full-image statistics adapted to nine MSI channels."""

    def __init__(
        self,
        ms_in_channels: int = 9,
        thresh_dark: float = 0.02,
        thresh_saturation: float = 0.98,
        input_max_value: float = 16383.0,
        eps: float = 1e-9,
    ):
        super().__init__()
        if ms_in_channels != 9:
            raise ValueError("MSIStatisticsV13 expects 9-channel MSI input.")
        self.ms_in_channels = ms_in_channels
        self.thresh_dark = thresh_dark
        self.thresh_saturation = thresh_saturation
        self.input_max_value = input_max_value
        self.eps = eps

    def _normalize_input(self, ms: torch.Tensor) -> torch.Tensor:
        if torch.max(ms).item() > 1.0:
            ms = ms / self.input_max_value
        return ms.clamp(0.0, 1.0)

    def _normalize_group(self, group: torch.Tensor) -> torch.Tensor:
        return group / (group.sum(dim=1, keepdim=True) + self.eps)

    def forward(self, ms: torch.Tensor) -> torch.Tensor:
        if ms.ndim != 4 or ms.shape[1] != self.ms_in_channels:
            raise ValueError(f"Expected MSI input shape (B, 9, H, W), got {tuple(ms.shape)}")

        ms = self._normalize_input(ms)
        batch_size, channels, _, _ = ms.shape
        flat_ms = ms.flatten(start_dim=2)
        valid_mask = (ms.mean(dim=1) > self.thresh_dark) & torch.all(
            ms < self.thresh_saturation, dim=1
        )
        flat_mask = valid_mask.flatten(start_dim=1)
        valid_count = flat_mask.sum(dim=1, keepdim=True)
        empty = valid_count == 0
        all_mean = flat_ms.mean(dim=2)
        safe_count = valid_count.clamp_min(1).to(dtype=ms.dtype)
        valid_mean = (flat_ms * flat_mask.unsqueeze(1).to(dtype=ms.dtype)).sum(dim=2) / safe_count
        mean = torch.where(empty, all_mean, valid_mean)

        brightness = flat_ms.sum(dim=1)
        bright_scores = brightness.masked_fill(~flat_mask, float("-inf"))
        dark_scores = brightness.masked_fill(~flat_mask, float("inf"))
        bright_index = bright_scores.argmax(dim=1)
        dark_index = dark_scores.argmin(dim=1)
        gather_index = lambda index: index.view(batch_size, 1, 1).expand(-1, channels, -1)
        bright = flat_ms.gather(2, gather_index(bright_index)).squeeze(2)
        dark = flat_ms.gather(2, gather_index(dark_index)).squeeze(2)

        masked_ms = flat_ms.masked_fill(~flat_mask.unsqueeze(1), float("-inf"))
        channel_max = masked_ms.amax(dim=2)
        bright = torch.where(empty, all_mean, bright)
        dark = torch.where(empty, all_mean, dark)
        channel_max = torch.where(empty, all_mean, channel_max)

        groups = torch.stack(
            [
                self._normalize_group(bright),
                self._normalize_group(channel_max),
                self._normalize_group(mean),
                self._normalize_group(dark),
            ],
            dim=1,
        )
        return groups.reshape(batch_size, channels * 4)


class MSIStatisticsMLPV13(nn.Module):
    def __init__(self, in_features: int = 36, hidden_features: int = 16, layer_num: int = 5, eps: float = 1e-6):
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
            x = layer(x)
        white_point = F.softplus(self.last_layer(x)) + self.eps
        return F.normalize(white_point, p=2, dim=1, eps=self.eps)


class PCACodebookColorConstancyV13(nn.Module):
    def __init__(self, ms_in_channels: int = 9, hidden_features: int = 16, layer_num: int = 5, eps: float = 1e-6):
        super().__init__()
        self.ms_statistics = MSIStatisticsV13(ms_in_channels=ms_in_channels, eps=eps)
        self.mlp = MSIStatisticsMLPV13(
            in_features=ms_in_channels * 4,
            hidden_features=hidden_features,
            layer_num=layer_num,
            eps=eps,
        )

    def forward(self, ms: torch.Tensor, rgb: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        del rgb
        ms_feature = self.ms_statistics(ms)
        return {"ms_feature": ms_feature, "white_point": self.mlp(ms_feature)}
