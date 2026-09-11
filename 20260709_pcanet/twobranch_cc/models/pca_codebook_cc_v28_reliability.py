from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v21 import OfficialEPCCBaseBranch
from twobranch_cc.models.pca_codebook_cc_v24_ablation import GradientCovarianceBranchV24, V24FusionFeatures


class ReliabilityFeaturesV28(nn.Module):
    """Inference-visible evidence for deciding whether an MSI residual is useful."""

    extra_features = 16 + 7 + 7 + 2

    def __init__(self, branch_features: int, input_max_value: float = 16383.0, eps: float = 1e-6):
        super().__init__()
        self.base_features = V24FusionFeatures(branch_features)
        self.input_max_value = float(input_max_value)
        self.eps = float(eps)
        self.output_features = self.base_features.output_features + self.extra_features

    def _normalize(self, value: torch.Tensor) -> torch.Tensor:
        if torch.max(value).detach() > 1.0:
            value = value / self.input_max_value
        return value.clamp(0.0, 1.0)

    def _image_quality(self, value: torch.Tensor) -> torch.Tensor:
        value = self._normalize(value)
        intensity = value.mean(dim=1)
        valid = (intensity > 0.02) & torch.all(value < 0.98, dim=1)
        channel_mean = value.mean(dim=(2, 3))
        channel_std = value.std(dim=(2, 3), unbiased=False)
        return torch.cat(
            [
                valid.float().mean(dim=(1, 2)).unsqueeze(1),
                (intensity <= 0.02).float().mean(dim=(1, 2)).unsqueeze(1),
                torch.any(value >= 0.98, dim=1).float().mean(dim=(1, 2)).unsqueeze(1),
                channel_mean.mean(dim=1, keepdim=True),
                channel_mean.std(dim=1, keepdim=True, unbiased=False),
                channel_std.mean(dim=1, keepdim=True),
                channel_std.std(dim=1, keepdim=True, unbiased=False),
            ],
            dim=1,
        )

    def _patch_dispersion(self, branch_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        illumination = branch_outputs["patch_illumination"]
        confidence = branch_outputs["patch_confidence"]
        white_point = branch_outputs["white_point"].unsqueeze(-1).unsqueeze(-1)
        cosine = (illumination * white_point).sum(dim=1).clamp(-1.0, 1.0)
        disagreement = 1.0 - cosine
        weights = confidence.squeeze(1)
        weighted_mean = (weights * disagreement).sum(dim=(1, 2), keepdim=True)
        weighted_variance = (weights * (disagreement - weighted_mean).square()).sum(dim=(1, 2), keepdim=True)
        return torch.cat([weighted_mean, weighted_variance.sqrt()], dim=1).flatten(1)

    def forward(self, base_outputs: Dict[str, torch.Tensor], branch_outputs: Dict[str, torch.Tensor], rgb: torch.Tensor, ms: torch.Tensor) -> torch.Tensor:
        v24 = self.base_features(base_outputs["white_point_base"], branch_outputs)
        rgb_feature = base_outputs["rgb_feature"]
        rgb_quality = self._image_quality(rgb)
        ms_quality = self._image_quality(ms)
        dispersion = self._patch_dispersion(branch_outputs)
        return torch.cat([v24, rgb_feature, rgb_quality, ms_quality, dispersion], dim=1)


class PCACodebookColorConstancyV28Reliability(nn.Module):
    """Frozen EPCC with an MSI residual proposal and a reliability-supervised gate."""

    def __init__(
        self,
        official_epcc_checkpoint: str,
        v14_grid_size: Tuple[int, int] = (8, 8),
        v14_hidden_channels: int = 32,
        v14_blur_sigma: float = 1.0,
        residual_hidden_features: int = 16,
        gate_hidden_features: int = 32,
        gate_bias: float = -3.0,
        max_residual_norm: float = 0.20,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.base_branch = OfficialEPCCBaseBranch(official_epcc_checkpoint, eps=eps)
        self.branch = GradientCovarianceBranchV24(9, v14_grid_size, v14_hidden_channels, v14_blur_sigma, eps=eps)
        self.reliability_features = ReliabilityFeaturesV28(self.branch.feature_channels, eps=eps)
        proposal_features = self.reliability_features.base_features.output_features
        reliability_features = self.reliability_features.output_features
        self.residual_head = nn.Sequential(
            nn.Linear(proposal_features, residual_hidden_features), nn.LeakyReLU(), nn.Linear(residual_hidden_features, 3)
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(reliability_features, gate_hidden_features), nn.LeakyReLU(), nn.Linear(gate_hidden_features, 1)
        )
        self.max_residual_norm = float(max_residual_norm)
        nn.init.constant_(self.confidence_head[-1].bias, gate_bias)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        base = self.base_branch(rgb)
        branch = self.branch(ms)
        v24_fusion = self.reliability_features.base_features(base["white_point_base"], branch)
        reliability = self.reliability_features(base, branch, rgb, ms)
        delta_wp = self.max_residual_norm * torch.tanh(self.residual_head(v24_fusion))
        candidate_white_point = F.normalize(base["white_point_base"] + delta_wp, p=2, dim=1, eps=1e-6)
        confidence_logit = self.confidence_head(reliability)
        confidence = torch.sigmoid(confidence_logit)
        white_point = F.normalize(base["white_point_base"] + confidence * delta_wp, p=2, dim=1, eps=1e-6)
        return {
            "rgb_feature": base["rgb_feature"],
            "white_point_base": base["white_point_base"],
            "branch_white_point": branch["white_point"],
            "branch_gradient_feature": branch["gradient_feature"],
            "branch_patch_confidence": branch["patch_confidence"],
            "reliability_features": reliability,
            "candidate_white_point": candidate_white_point,
            "confidence_logit": confidence_logit,
            "confidence": confidence,
            "delta_wp": delta_wp,
            "white_point": white_point,
        }
