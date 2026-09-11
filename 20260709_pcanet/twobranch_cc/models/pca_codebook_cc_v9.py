from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F


def _safe_log_weights(weights: torch.Tensor, eps: float) -> torch.Tensor:
    return weights.clamp_min(eps).log()


def _masked_weighted_mean(flat_img: torch.Tensor, flat_mask: torch.Tensor, eps: float) -> torch.Tensor:
    weights = flat_mask / flat_mask.sum(dim=1, keepdim=True).clamp_min(eps)
    return torch.sum(flat_img * weights.unsqueeze(1), dim=2)


def _masked_brightness_soft_extreme(
    flat_img: torch.Tensor,
    flat_mask: torch.Tensor,
    inverse: bool,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    brightness = flat_img.sum(dim=1)
    logits = (-temperature if inverse else temperature) * brightness + _safe_log_weights(flat_mask, eps)
    weights = F.softmax(logits, dim=1)
    return torch.sum(flat_img * weights.unsqueeze(1), dim=2)


def _masked_channel_soft_max(
    flat_img: torch.Tensor,
    flat_mask: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    logits = temperature * flat_img + _safe_log_weights(flat_mask, eps).unsqueeze(1)
    weights = F.softmax(logits, dim=2)
    return torch.sum(flat_img * weights, dim=2)


class MSIStatistics(nn.Module):
    def __init__(
        self,
        thresh_dark: float = 0.02,
        thresh_saturation: float = 0.98,
        temperature: float = 20.0,
        eps: float = 1e-6,
        input_max_value: float = 16383.0,
    ):
        super().__init__()
        self.thresh_dark = thresh_dark
        self.thresh_saturation = thresh_saturation
        self.temperature = temperature
        self.eps = eps
        self.input_max_value = input_max_value

    def _normalize_input(self, ms: torch.Tensor) -> torch.Tensor:
        if torch.max(ms).item() > 1.0:
            ms = ms / self.input_max_value
        return ms.clamp_(0.0, 1.0)

    def _valid_mask(self, ms: torch.Tensor) -> torch.Tensor:
        bright_enough = ms.mean(dim=1, keepdim=True) > self.thresh_dark
        unsaturated = torch.all(ms < self.thresh_saturation, dim=1, keepdim=True)
        return (bright_enough & unsaturated).to(dtype=ms.dtype)

    def forward(self, ms: torch.Tensor) -> torch.Tensor:
        ms = self._normalize_input(ms)
        valid_mask = self._valid_mask(ms)
        flat_ms = ms.flatten(start_dim=2)
        flat_mask = valid_mask.flatten(start_dim=2).squeeze(1)
        fallback_mask = torch.ones_like(flat_mask)
        empty = flat_mask.sum(dim=1, keepdim=True) <= self.eps
        flat_mask = torch.where(empty, fallback_mask, flat_mask)

        bright = _masked_brightness_soft_extreme(
            flat_ms, flat_mask, inverse=False, temperature=self.temperature, eps=self.eps
        )
        channel_max = _masked_channel_soft_max(flat_ms, flat_mask, temperature=self.temperature, eps=self.eps)
        mean = _masked_weighted_mean(flat_ms, flat_mask, eps=self.eps)
        dark = _masked_brightness_soft_extreme(
            flat_ms, flat_mask, inverse=True, temperature=self.temperature, eps=self.eps
        )
        features = torch.cat([bright, channel_max, mean, dark], dim=1)
        return features / features.sum(dim=1, keepdim=True).clamp_min(self.eps)


class MSIStatisticsMLP(nn.Module):
    def __init__(
        self,
        in_features: int = 36,
        hidden_features: int = 16,
        layer_num: int = 5,
        eps: float = 1e-6,
    ):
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


class PCACodebookColorConstancyV9(nn.Module):
    def __init__(
        self,
        ms_in_channels: int = 9,
        hidden_features: int = 16,
        layer_num: int = 5,
        eps: float = 1e-6,
    ):
        super().__init__()
        if ms_in_channels != 9:
            raise ValueError("PCACodebookColorConstancyV9 expects 9-channel MSI input.")
        self.ms_statistics = MSIStatistics(eps=eps)
        self.mlp = MSIStatisticsMLP(
            in_features=ms_in_channels * 4,
            hidden_features=hidden_features,
            layer_num=layer_num,
            eps=eps,
        )

    def forward(self, ms: torch.Tensor, rgb: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        del rgb
        ms_feature = self.ms_statistics(ms)
        white_point = self.mlp(ms_feature)
        return {
            "ms_feature": ms_feature,
            "white_point": white_point,
        }
