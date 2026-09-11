from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v21 import (
    OfficialEPCCBaseBranch,
    OfficialEPCCMLP,
    OfficialEPCCStatistics,
)


class GradientCovarianceBranchV24(nn.Module):
    """V14-style gradient covariance branch supporting RGB or 9-channel MSI."""

    def __init__(
        self,
        in_channels: int,
        grid_size: Tuple[int, int] = (8, 8),
        hidden_channels: int = 32,
        blur_sigma: float = 1.0,
        input_max_value: float = 16383.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if in_channels not in (3, 9):
            raise ValueError("V24 covariance branch supports 3-channel RGB or 9-channel MSI.")
        self.in_channels = in_channels
        self.grid_size = tuple(int(value) for value in grid_size)
        self.blur_sigma = float(blur_sigma)
        self.input_max_value = float(input_max_value)
        self.eps = eps
        self.feature_channels = in_channels * (in_channels + 1) // 2
        upper = torch.triu_indices(in_channels, in_channels)
        self.register_buffer("upper_rows", upper[0], persistent=False)
        self.register_buffer("upper_cols", upper[1], persistent=False)

        if blur_sigma > 0:
            positions = torch.arange(-2, 3, dtype=torch.float32)
            kernel_1d = torch.exp(-(positions.square()) / (2 * blur_sigma**2))
            kernel_1d = kernel_1d / kernel_1d.sum()
            self.register_buffer("blur_kernel", (kernel_1d[:, None] * kernel_1d[None, :])[None, None], persistent=False)
        else:
            self.register_buffer("blur_kernel", torch.empty(0), persistent=False)

        dx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
        self.register_buffer("dx_kernel", dx[None, None], persistent=False)
        self.register_buffer("dy_kernel", dx.T[None, None], persistent=False)
        self.feature_net = nn.Sequential(
            nn.Conv2d(self.feature_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
        )
        self.patch_illumination = nn.Conv2d(hidden_channels, 3, kernel_size=1)
        self.patch_confidence = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def _normalize(self, value: torch.Tensor) -> torch.Tensor:
        if torch.max(value).detach() > 1.0:
            value = value / self.input_max_value
        return value.clamp(0.0, 1.0)

    def _covariance_features(self, value: torch.Tensor) -> torch.Tensor:
        value = self._normalize(value)
        valid = (value.mean(dim=1, keepdim=True) > 0.02) & torch.all(value < 0.98, dim=1, keepdim=True)
        if self.blur_sigma > 0:
            radius = self.blur_kernel.shape[-1] // 2
            kernel = self.blur_kernel.to(dtype=value.dtype, device=value.device).expand(self.in_channels, 1, -1, -1)
            value = F.conv2d(F.pad(value, (radius, radius, radius, radius), mode="replicate"), kernel, groups=self.in_channels)
        dx_kernel = self.dx_kernel.to(dtype=value.dtype, device=value.device).expand(self.in_channels, 1, -1, -1)
        dy_kernel = self.dy_kernel.to(dtype=value.dtype, device=value.device).expand(self.in_channels, 1, -1, -1)
        padded = F.pad(value, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(padded, dx_kernel, groups=self.in_channels)
        gy = F.conv2d(padded, dy_kernel, groups=self.in_channels)
        grid_h, grid_w = self.grid_size
        weights = valid.to(dtype=value.dtype)
        raw_weight_sum = F.adaptive_avg_pool2d(weights, (grid_h, grid_w))
        weight_sum = raw_weight_sum.clamp_min(self.eps)
        features = []
        for gradients in (gx, gy):
            mean = F.adaptive_avg_pool2d(gradients * weights, (grid_h, grid_w)) / weight_sum
            products = (gradients.unsqueeze(1) * gradients.unsqueeze(2) * weights.unsqueeze(1)).reshape(
                value.shape[0], self.in_channels * self.in_channels, value.shape[2], value.shape[3]
            )
            second = (F.adaptive_avg_pool2d(products, (grid_h, grid_w)) / weight_sum).reshape(
                value.shape[0], self.in_channels, self.in_channels, grid_h, grid_w
            )
            covariance = second - mean.unsqueeze(2) * mean.unsqueeze(1)
            features.append(covariance)
        covariance = (features[0] + features[1]) * (raw_weight_sum > self.eps).to(value.dtype).unsqueeze(1)
        return F.normalize(covariance[:, self.upper_rows, self.upper_cols], p=2, dim=1, eps=self.eps)

    def forward(self, value: torch.Tensor) -> Dict[str, torch.Tensor]:
        if value.ndim != 4 or value.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels}-channel input, got {tuple(value.shape)}")
        gradient_feature = self._covariance_features(value)
        hidden = self.feature_net(gradient_feature)
        patch_illumination = F.normalize(F.softplus(self.patch_illumination(hidden)) + self.eps, p=2, dim=1, eps=self.eps)
        patch_confidence = F.softplus(self.patch_confidence(hidden))
        patch_confidence = patch_confidence / patch_confidence.sum(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        white_point = F.normalize((patch_illumination * patch_confidence).sum(dim=(2, 3)), p=2, dim=1, eps=self.eps)
        return {
            "gradient_feature": gradient_feature,
            "patch_illumination": patch_illumination,
            "patch_confidence": patch_confidence,
            "white_point": white_point,
        }


class V24FusionFeatures(nn.Module):
    def __init__(self, branch_features: int):
        super().__init__()
        self.output_features = 3 + 3 + 3 + 1 + branch_features + branch_features + 4

    def forward(self, base_wp: torch.Tensor, branch_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        branch_wp = branch_outputs["white_point"]
        diff = branch_wp - base_wp
        cosine = F.cosine_similarity(branch_wp, base_wp, dim=1).unsqueeze(1)
        gradient = branch_outputs["gradient_feature"]
        confidence = branch_outputs["patch_confidence"].flatten(1)
        return torch.cat(
            [base_wp, branch_wp, diff, cosine, gradient.mean(dim=(2, 3)), gradient.flatten(2).std(dim=2, unbiased=False),
             confidence.mean(dim=1, keepdim=True), confidence.std(dim=1, keepdim=True, unbiased=False),
             confidence.max(dim=1, keepdim=True).values,
             -(confidence.clamp_min(1e-8) * confidence.clamp_min(1e-8).log()).sum(dim=1, keepdim=True)],
            dim=1,
        )


class PCACodebookColorConstancyV24Ablation(nn.Module):
    """Frozen EPCC plus a trainable RGB/MSI covariance correction branch."""

    def __init__(self, official_epcc_checkpoint: str, branch_input: str = "msi", v14_grid_size=(8, 8),
                 v14_hidden_channels: int = 32, v14_blur_sigma: float = 1.0,
                 residual_hidden_features: int = 16, gate_hidden_features: int = 32,
                 gate_bias: float = -3.0, max_residual_norm: float = 0.20, eps: float = 1e-6):
        super().__init__()
        if branch_input not in {"rgb", "msi"}:
            raise ValueError("branch_input must be 'rgb' or 'msi'.")
        self.branch_input = branch_input
        in_channels = 3 if branch_input == "rgb" else 9
        self.base_branch = OfficialEPCCBaseBranch(official_epcc_checkpoint, eps=eps)
        self.branch = GradientCovarianceBranchV24(in_channels, v14_grid_size, v14_hidden_channels, v14_blur_sigma, eps=eps)
        self.fusion_features = V24FusionFeatures(self.branch.feature_channels)
        fusion_features = self.fusion_features.output_features
        self.confidence_head = nn.Sequential(nn.Linear(fusion_features, gate_hidden_features), nn.LeakyReLU(), nn.Linear(gate_hidden_features, 1))
        self.residual_head = nn.Sequential(nn.Linear(fusion_features, residual_hidden_features), nn.LeakyReLU(), nn.Linear(residual_hidden_features, 3))
        self.max_residual_norm = float(max_residual_norm)
        nn.init.constant_(self.confidence_head[-1].bias, gate_bias)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        base = self.base_branch(rgb)
        branch = self.branch(rgb if self.branch_input == "rgb" else ms)
        fusion = self.fusion_features(base["white_point_base"], branch)
        confidence_logit = self.confidence_head(fusion)
        confidence = torch.sigmoid(confidence_logit)
        delta_wp = self.max_residual_norm * torch.tanh(self.residual_head(fusion))
        white_point = F.normalize(base["white_point_base"] + confidence * delta_wp, p=2, dim=1, eps=1e-6)
        return {"rgb_feature": base["rgb_feature"], "white_point_base": base["white_point_base"],
                "branch_white_point": branch["white_point"], "branch_gradient_feature": branch["gradient_feature"],
                "branch_patch_confidence": branch["patch_confidence"], "confidence_logit": confidence_logit,
                "confidence": confidence, "delta_wp": delta_wp, "white_point": white_point}


class EPCCOnlyV24Ablation(nn.Module):
    """Single trainable EPCC-shaped RGB model, with frozen EPCC only for hard labels."""

    def __init__(self, official_epcc_checkpoint: str, eps: float = 1e-6):
        super().__init__()
        self.base_branch = OfficialEPCCBaseBranch(official_epcc_checkpoint, eps=eps)
        self.rgb_statistics = OfficialEPCCStatistics()
        self.rgb_mlp = OfficialEPCCMLP(eps=eps)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        del ms
        base = self.base_branch(rgb)
        prediction = self.rgb_mlp(self.rgb_statistics(rgb))
        return {"white_point_base": base["white_point_base"], "branch_white_point": prediction,
                "white_point": prediction, "confidence": torch.ones((rgb.shape[0], 1), device=rgb.device),
                "confidence_logit": torch.zeros((rgb.shape[0], 1), device=rgb.device),
                "delta_wp": prediction - base["white_point_base"]}
