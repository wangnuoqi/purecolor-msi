from __future__ import annotations

import torch
from torch import nn

from twobranch_cc.models.pca_codebook_cc_v30_reliable_fusion import PCACodebookColorConstancyV30ReliableFusion


class PCACodebookColorConstancyV33ParetoGating(PCACodebookColorConstancyV30ReliableFusion):
    """V30 proposal path with a continuous action-aware fusion strength."""

    def __init__(self, *args, **kwargs):
        kwargs["safe_feature_mode"] = "action"
        super().__init__(*args, **kwargs)
        features = self.reliability_features.output_features + 9
        hidden = self.risk_head[0].out_features
        self.alpha_head = nn.Sequential(nn.Linear(features, hidden), nn.LeakyReLU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.alpha_head[-1].bias, self.risk_head[-1].bias.detach().item())

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor):
        outputs = super().forward(rgb, ms)
        alpha_input = torch.cat([outputs["reliability_features"], outputs["action_features"]], dim=1)
        alpha_logit = self.alpha_head(alpha_input)
        outputs["alpha_logit"] = alpha_logit
        outputs["alpha"] = torch.sigmoid(alpha_logit)
        return outputs

