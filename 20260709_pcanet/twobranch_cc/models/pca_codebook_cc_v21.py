from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F
import kornia

from twobranch_cc.models.pca_codebook_cc_v14 import PCACodebookColorConstancyV14


class OfficialEPCCMLP(nn.Module):
    """Official EPCC MLP, including its raw rg/1/bg output parameterization."""

    def __init__(self, in_features: int = 16, hidden_features: int = 8, layer_num: int = 5, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.first_layer = nn.Sequential(nn.Linear(in_features, hidden_features), nn.LeakyReLU())
        self.hidden_layer = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_features, hidden_features), nn.LeakyReLU()) for _ in range(layer_num)]
        )
        self.last_layer = nn.Linear(hidden_features, 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.first_layer(features)
        for layer in self.hidden_layer:
            x = layer(x)
        out = self.last_layer(x)
        white_point = torch.cat([out[:, 0:1], torch.ones_like(out[:, 0:1]), out[:, 1:2]], dim=1)
        return F.normalize(white_point, p=2, dim=1, eps=self.eps)


class OfficialEPCCStatistics(nn.Module):
    """Exact batched equivalent of EPCC's extract_statistical_features."""

    def __init__(self, thresh_dark: float = 0.02, thresh_saturation: float = 0.98, eps: float = 1e-9):
        super().__init__()
        self.thresh_dark = thresh_dark
        self.thresh_saturation = thresh_saturation
        self.eps = eps

    def _extract(self, image: torch.Tensor, saturation: float) -> torch.Tensor:
        batch_size, channels, height, width = image.shape
        flat = image.reshape(batch_size, channels, height * width)
        mask = (flat.mean(dim=1) > self.thresh_dark) & torch.all(flat < saturation, dim=1)
        features = []
        for index in range(batch_size):
            valid = flat[index, :, mask[index]]
            if valid.shape[1] == 0:
                mean_value = flat[index].mean(dim=1)
                stats = torch.stack([mean_value, mean_value, mean_value, mean_value], dim=0)
            else:
                bright = valid[:, valid.sum(dim=0).argmax()]
                channel_max = valid.max(dim=1).values
                mean_value = valid.mean(dim=1)
                dark = valid[:, valid.sum(dim=0).argmin()]
                stats = torch.stack([bright, channel_max, mean_value, dark], dim=0)
            stats = stats / (stats.sum(dim=1, keepdim=True) + self.eps)
            features.append(stats[:, [0, -1]].reshape(-1))
        return torch.stack(features, dim=0)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        rgb_features = self._extract(rgb, self.thresh_saturation)
        edge = kornia.filters.sobel(rgb)
        edge_features = self._extract(edge, float("inf"))
        return torch.cat([rgb_features, edge_features], dim=1)


class OfficialEPCCBaseBranch(nn.Module):
    """Exact local equivalent of the official EPCC checkpoint used for comparison."""

    def __init__(self, checkpoint_path: str, eps: float = 1e-6):
        super().__init__()
        self.rgb_statistics = OfficialEPCCStatistics()
        self.rgb_mlp = OfficialEPCCMLP(
            in_features=16,
            hidden_features=8,
            layer_num=5,
            eps=eps,
        )
        self.load_official_checkpoint(checkpoint_path)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def load_official_checkpoint(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Official EPCC checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        cleaned = {}
        for key, value in state.items():
            key = key.replace("module.", "", 1).replace("model.", "", 1)
            cleaned[key] = value
        self.rgb_mlp.load_state_dict(cleaned, strict=True)

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            rgb_feature = self.rgb_statistics(rgb)
            white_point_base = self.rgb_mlp(rgb_feature)
        return {"rgb_feature": rgb_feature, "white_point_base": white_point_base}


class V21FusionFeatures(nn.Module):
    """Build a confidence descriptor from both predictions and MSI consistency."""

    output_features = 104

    def forward(self, base_wp: torch.Tensor, msi_outputs: Dict[str, torch.Tensor], include_msi_white_point: bool = True) -> torch.Tensor:
        msi_wp = msi_outputs["white_point"]
        gradient = msi_outputs["gradient_feature"]
        patch_confidence = msi_outputs["patch_confidence"]
        if include_msi_white_point:
            diff = msi_wp - base_wp
            cosine = F.cosine_similarity(msi_wp, base_wp, dim=1).unsqueeze(1)
        else:
            msi_wp = torch.zeros_like(msi_wp)
            diff = torch.zeros_like(base_wp)
            cosine = torch.zeros(base_wp.shape[0], 1, device=base_wp.device, dtype=base_wp.dtype)
        gradient_mean = gradient.mean(dim=(2, 3))
        gradient_std = gradient.flatten(2).std(dim=2, unbiased=False)
        conf_flat = patch_confidence.flatten(1)
        conf_mean = conf_flat.mean(dim=1, keepdim=True)
        conf_std = conf_flat.std(dim=1, keepdim=True, unbiased=False)
        conf_max = conf_flat.max(dim=1, keepdim=True).values
        entropy = -(conf_flat.clamp_min(1e-8) * conf_flat.clamp_min(1e-8).log()).sum(dim=1, keepdim=True)
        return torch.cat(
            [base_wp, msi_wp, diff, cosine, gradient_mean, gradient_std, conf_mean, conf_std, conf_max, entropy],
            dim=1,
        )


class PCACodebookColorConstancyV21(nn.Module):
    """Frozen official EPCC plus confidence-gated, bounded MSI correction."""

    def __init__(
        self,
        official_epcc_checkpoint: str,
        v14_grid_size=(8, 8),
        v14_hidden_channels: int = 32,
        v14_blur_sigma: float = 1.0,
        residual_hidden_features: int = 16,
        gate_hidden_features: int = 32,
        gate_bias: float = -3.0,
        max_residual_norm: float = 0.20,
        include_msi_white_point: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.max_residual_norm = float(max_residual_norm)
        self.include_msi_white_point = bool(include_msi_white_point)
        self.base_branch = OfficialEPCCBaseBranch(official_epcc_checkpoint, eps=eps)
        self.v14_branch = PCACodebookColorConstancyV14(
            grid_size=v14_grid_size,
            hidden_channels=v14_hidden_channels,
            blur_sigma=v14_blur_sigma,
            eps=eps,
        )
        self.fusion_features = V21FusionFeatures()
        self.confidence_head = nn.Sequential(
            nn.Linear(V21FusionFeatures.output_features, gate_hidden_features),
            nn.LeakyReLU(),
            nn.Linear(gate_hidden_features, 1),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(V21FusionFeatures.output_features, residual_hidden_features),
            nn.LeakyReLU(),
            nn.Linear(residual_hidden_features, 3),
        )
        nn.init.constant_(self.confidence_head[-1].bias, gate_bias)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        base_outputs = self.base_branch(rgb)
        msi_outputs = self.v14_branch(ms=ms)
        fusion_features = self.fusion_features(
            base_outputs["white_point_base"],
            msi_outputs,
            include_msi_white_point=self.include_msi_white_point,
        )
        confidence_logit = self.confidence_head(fusion_features)
        confidence = torch.sigmoid(confidence_logit)
        residual_raw = self.residual_head(fusion_features)
        delta_wp = self.max_residual_norm * torch.tanh(residual_raw)
        white_point = F.normalize(
            base_outputs["white_point_base"] + confidence * delta_wp,
            p=2,
            dim=1,
            eps=1e-6,
        )
        return {
            "rgb_feature": base_outputs["rgb_feature"],
            "white_point_base": base_outputs["white_point_base"],
            "v14_gradient_feature": msi_outputs["gradient_feature"],
            "v14_patch_illumination": msi_outputs["patch_illumination"],
            "v14_patch_confidence": msi_outputs["patch_confidence"],
            "v14_white_point": msi_outputs["white_point"],
            "fusion_features": fusion_features,
            "confidence_logit": confidence_logit,
            "confidence": confidence,
            "delta_wp": delta_wp,
            "white_point": white_point,
        }
