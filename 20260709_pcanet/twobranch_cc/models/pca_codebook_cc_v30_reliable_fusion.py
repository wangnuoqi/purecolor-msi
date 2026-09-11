from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.pca_codebook_cc_v21 import OfficialEPCCBaseBranch
from twobranch_cc.models.pca_codebook_cc_v24_ablation import GradientCovarianceBranchV24
from twobranch_cc.models.pca_codebook_cc_v28_reliability import ReliabilityFeaturesV28


def make_action_features(base_wp: torch.Tensor, candidate_wp: torch.Tensor, delta_wp: torch.Tensor, branch_wp: torch.Tensor) -> torch.Tensor:
    """Describe the proposal action using quantities available at inference."""
    movement = candidate_wp - base_wp
    delta_norm = delta_wp.norm(dim=1, keepdim=True)
    base_candidate_cosine = F.cosine_similarity(base_wp, candidate_wp, dim=1).unsqueeze(1)
    candidate_branch_cosine = F.cosine_similarity(candidate_wp, branch_wp, dim=1).unsqueeze(1)
    return torch.cat([delta_wp, delta_norm, movement, base_candidate_cosine, candidate_branch_cosine], dim=1)


class PCACodebookColorConstancyV30ReliableFusion(nn.Module):
    """Frozen EPCC, MSI proposal, and separate EPCC-risk/action-safety heads."""

    def __init__(self, official_epcc_checkpoint: str, v14_grid_size=(8, 8), v14_hidden_channels=32,
                 v14_blur_sigma=1.0, residual_hidden_features=16, gate_hidden_features=32,
                 gate_bias=-3.0, max_residual_norm=0.20, safe_feature_mode="base", eps=1e-6):
        super().__init__()
        self.base_branch = OfficialEPCCBaseBranch(official_epcc_checkpoint, eps=eps)
        self.branch = GradientCovarianceBranchV24(9, v14_grid_size, v14_hidden_channels, v14_blur_sigma, eps=eps)
        self.reliability_features = ReliabilityFeaturesV28(self.branch.feature_channels, eps=eps)
        if safe_feature_mode not in {"base", "action"}:
            raise ValueError("safe_feature_mode must be 'base' or 'action'.")
        self.safe_feature_mode = safe_feature_mode
        proposal_features = self.reliability_features.base_features.output_features
        reliability_features = self.reliability_features.output_features
        self.residual_head = nn.Sequential(nn.Linear(proposal_features, residual_hidden_features), nn.LeakyReLU(), nn.Linear(residual_hidden_features, 3))
        self.risk_head = nn.Sequential(nn.Linear(reliability_features, gate_hidden_features), nn.LeakyReLU(), nn.Linear(gate_hidden_features, 1))
        safe_features = reliability_features + (9 if safe_feature_mode == "action" else 0)
        self.safe_head = nn.Sequential(nn.Linear(safe_features, gate_hidden_features), nn.LeakyReLU(), nn.Linear(gate_hidden_features, 1))
        self.max_residual_norm = float(max_residual_norm)
        nn.init.constant_(self.risk_head[-1].bias, gate_bias)
        nn.init.constant_(self.safe_head[-1].bias, gate_bias)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor):
        base = self.base_branch(rgb)
        branch = self.branch(ms)
        proposal_features = self.reliability_features.base_features(base["white_point_base"], branch)
        reliability = self.reliability_features(base, branch, rgb, ms)
        delta_wp = self.max_residual_norm * torch.tanh(self.residual_head(proposal_features))
        candidate = F.normalize(base["white_point_base"] + delta_wp, p=2, dim=1, eps=1e-6)
        action_features = make_action_features(base["white_point_base"], candidate, delta_wp, branch["white_point"])
        risk_logit = self.risk_head(reliability)
        safe_input = torch.cat([reliability, action_features], dim=1) if self.safe_feature_mode == "action" else reliability
        safe_logit = self.safe_head(safe_input)
        return {"white_point_base": base["white_point_base"], "branch_white_point": branch["white_point"],
                "candidate_white_point": candidate, "delta_wp": delta_wp, "risk_logit": risk_logit,
                "safe_logit": safe_logit, "risk": torch.sigmoid(risk_logit), "safe": torch.sigmoid(safe_logit),
                "reliability_features": reliability, "action_features": action_features}
