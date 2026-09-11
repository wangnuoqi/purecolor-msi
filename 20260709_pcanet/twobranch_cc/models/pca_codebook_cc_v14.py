from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class MSIGradientCovarianceV14(nn.Module):
    """Extract orientation-pooled spectral gradient covariance on a fixed grid."""

    def __init__(
        self,
        ms_in_channels: int = 9,
        grid_size: Tuple[int, int] = (8, 8),
        blur_sigma: float = 1.0,
        blur_kernel_size: int = 5,
        input_max_value: float = 16383.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if ms_in_channels != 9:
            raise ValueError("MSIGradientCovarianceV14 expects 9-channel MSI input.")
        if len(grid_size) != 2 or min(grid_size) <= 0:
            raise ValueError("grid_size must contain two positive integers.")
        if blur_kernel_size % 2 == 0 or blur_kernel_size < 1:
            raise ValueError("blur_kernel_size must be a positive odd integer.")
        self.ms_in_channels = ms_in_channels
        self.grid_size = tuple(int(value) for value in grid_size)
        self.blur_sigma = float(blur_sigma)
        self.input_max_value = float(input_max_value)
        self.eps = eps
        upper = torch.triu_indices(ms_in_channels, ms_in_channels)
        self.register_buffer("upper_rows", upper[0], persistent=False)
        self.register_buffer("upper_cols", upper[1], persistent=False)

        if self.blur_sigma > 0:
            radius = blur_kernel_size // 2
            positions = torch.arange(-radius, radius + 1, dtype=torch.float32)
            kernel_1d = torch.exp(-(positions.square()) / (2 * self.blur_sigma**2))
            kernel_1d = kernel_1d / kernel_1d.sum()
            kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
            self.register_buffer("blur_kernel", kernel_2d[None, None], persistent=False)
        else:
            self.register_buffer("blur_kernel", torch.empty(0), persistent=False)

        dx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 8.0
        dy = dx.T
        self.register_buffer("dx_kernel", dx[None, None], persistent=False)
        self.register_buffer("dy_kernel", dy[None, None], persistent=False)

    def _normalize_input(self, ms: torch.Tensor) -> torch.Tensor:
        if torch.max(ms).detach() > 1.0:
            ms = ms / self.input_max_value
        return ms.clamp(0.0, 1.0)

    def _blur(self, ms: torch.Tensor) -> torch.Tensor:
        if self.blur_sigma <= 0:
            return ms
        radius = self.blur_kernel.shape[-1] // 2
        kernel = self.blur_kernel.to(dtype=ms.dtype, device=ms.device).expand(self.ms_in_channels, 1, -1, -1)
        ms = F.pad(ms, (radius, radius, radius, radius), mode="replicate")
        return F.conv2d(ms, kernel, groups=self.ms_in_channels)

    def _gradients(self, ms: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dx_kernel = self.dx_kernel.to(dtype=ms.dtype, device=ms.device).expand(self.ms_in_channels, 1, -1, -1)
        dy_kernel = self.dy_kernel.to(dtype=ms.dtype, device=ms.device).expand(self.ms_in_channels, 1, -1, -1)
        padded = F.pad(ms, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(padded, dx_kernel, groups=self.ms_in_channels)
        gy = F.conv2d(padded, dy_kernel, groups=self.ms_in_channels)
        return gx, gy

    @staticmethod
    def _combine_directional_covariances(gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        """Return Cov(gx) + Cov(gy) for matrices shaped (pixels, channels)."""
        if gx.ndim != 2 or gy.ndim != 2 or gx.shape != gy.shape:
            raise ValueError("gx and gy must have the same (pixels, channels) shape.")
        if gx.shape[0] < 2:
            return torch.zeros(gx.shape[1], gx.shape[1], device=gx.device, dtype=gx.dtype)
        gx_centered = gx - gx.mean(dim=0, keepdim=True)
        gy_centered = gy - gy.mean(dim=0, keepdim=True)
        return (gx_centered.T @ gx_centered + gy_centered.T @ gy_centered) / (gx.shape[0] - 1)

    def _grid_covariance(self, gx: torch.Tensor, gy: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        grid_h, grid_w = self.grid_size
        batch_size, channels, height, width = gx.shape
        weights = valid_mask.to(dtype=gx.dtype)
        weight_sum = F.adaptive_avg_pool2d(weights, (grid_h, grid_w))
        safe_weight_sum = weight_sum.clamp_min(self.eps)
        gx_mean = F.adaptive_avg_pool2d(gx * weights, (grid_h, grid_w)) / safe_weight_sum
        gy_mean = F.adaptive_avg_pool2d(gy * weights, (grid_h, grid_w)) / safe_weight_sum
        gx_products = (gx.unsqueeze(1) * gx.unsqueeze(2) * weights.unsqueeze(1)).reshape(
            batch_size, channels * channels, height, width
        )
        gy_products = (gy.unsqueeze(1) * gy.unsqueeze(2) * weights.unsqueeze(1)).reshape(
            batch_size, channels * channels, height, width
        )
        gx_second = (F.adaptive_avg_pool2d(gx_products, (grid_h, grid_w)) / safe_weight_sum).reshape(
            batch_size, channels, channels, grid_h, grid_w
        )
        gy_second = (F.adaptive_avg_pool2d(gy_products, (grid_h, grid_w)) / safe_weight_sum).reshape(
            batch_size, channels, channels, grid_h, grid_w
        )
        cov_x = gx_second - gx_mean.unsqueeze(2) * gx_mean.unsqueeze(1)
        cov_y = gy_second - gy_mean.unsqueeze(2) * gy_mean.unsqueeze(1)
        return (cov_x + cov_y) * (weight_sum > self.eps).to(dtype=gx.dtype).unsqueeze(1)

    def forward(self, ms: torch.Tensor) -> torch.Tensor:
        if ms.ndim != 4 or ms.shape[1] != self.ms_in_channels:
            raise ValueError(f"Expected MSI input shape (B, 9, H, W), got {tuple(ms.shape)}")
        normalized_ms = self._normalize_input(ms)
        valid_mask = (
            (normalized_ms.mean(dim=1, keepdim=True) > 0.02)
            & torch.all(normalized_ms < 0.98, dim=1, keepdim=True)
        )
        ms = self._blur(normalized_ms)
        gx, gy = self._gradients(ms)
        covariance = self._grid_covariance(gx, gy, valid_mask)
        features = covariance[:, self.upper_rows, self.upper_cols]
        return F.normalize(features, p=2, dim=1, eps=self.eps)


class PCACodebookColorConstancyV14(nn.Module):
    def __init__(
        self,
        ms_in_channels: int = 9,
        grid_size: Tuple[int, int] = (8, 8),
        hidden_channels: int = 32,
        blur_sigma: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.gradient_statistics = MSIGradientCovarianceV14(
            ms_in_channels=ms_in_channels,
            grid_size=grid_size,
            blur_sigma=blur_sigma,
            eps=eps,
        )
        self.feature_net = nn.Sequential(
            nn.Conv2d(45, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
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
