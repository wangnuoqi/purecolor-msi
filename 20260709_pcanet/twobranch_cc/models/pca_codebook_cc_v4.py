from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.ms_conf_branch import MSConfidenceNet
from twobranch_cc.models.pca_codebook_cc import (
    CameraProjection,
    ReflectanceCodebook,
    SpectralIlluminationNet,
    broadcast_patch_tensor,
    build_patch_ms_features,
)


def _safe_log_weights(weights: torch.Tensor, eps: float) -> torch.Tensor:
    return weights.clamp_min(eps).log()


def _normalize_rgb_vectors(values: torch.Tensor, eps: float) -> torch.Tensor:
    chroma = values / values.sum(dim=1, keepdim=True).clamp_min(eps)
    return torch.stack([chroma[:, 0], chroma[:, 2]], dim=1)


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


def _sobel_magnitude(rgb: torch.Tensor) -> torch.Tensor:
    kernel_x = rgb.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3)
    kernel_y = rgb.new_tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
    ).view(1, 1, 3, 3)
    channels = rgb.shape[1]
    kernel_x = kernel_x.expand(channels, 1, 3, 3)
    kernel_y = kernel_y.expand(channels, 1, 3, 3)
    grad_x = F.conv2d(rgb, kernel_x, padding=1, groups=channels)
    grad_y = F.conv2d(rgb, kernel_y, padding=1, groups=channels)
    return torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-12)


class EPCCStatistics(nn.Module):
    def __init__(
        self,
        thresh_dark: float = 0.02,
        thresh_saturation: float = 0.98,
        temperature: float = 20.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.thresh_dark = thresh_dark
        self.thresh_saturation = thresh_saturation
        self.temperature = temperature
        self.eps = eps

    def _valid_mask(self, rgb: torch.Tensor) -> torch.Tensor:
        bright_enough = rgb.mean(dim=1, keepdim=True) > self.thresh_dark
        unsaturated = torch.all(rgb < self.thresh_saturation, dim=1, keepdim=True)
        return (bright_enough & unsaturated).to(dtype=rgb.dtype)

    def _extract_single(self, image: torch.Tensor, valid_mask: torch.Tensor, extra_mask: torch.Tensor | None) -> torch.Tensor:
        mask = valid_mask if extra_mask is None else valid_mask * extra_mask
        flat_img = image.flatten(start_dim=2)
        flat_mask = mask.flatten(start_dim=2).squeeze(1)
        fallback_mask = valid_mask.flatten(start_dim=2).squeeze(1)
        empty = flat_mask.sum(dim=1, keepdim=True) <= self.eps
        flat_mask = torch.where(empty, fallback_mask, flat_mask)

        bright = _masked_brightness_soft_extreme(
            flat_img, flat_mask, inverse=False, temperature=self.temperature, eps=self.eps
        )
        channel_max = _masked_channel_soft_max(flat_img, flat_mask, temperature=self.temperature, eps=self.eps)
        mean = _masked_weighted_mean(flat_img, flat_mask, eps=self.eps)
        dark = _masked_brightness_soft_extreme(
            flat_img, flat_mask, inverse=True, temperature=self.temperature, eps=self.eps
        )
        stats = torch.stack([bright, channel_max, mean, dark], dim=1).reshape(image.shape[0] * 4, 3)
        return _normalize_rgb_vectors(stats, eps=self.eps).reshape(image.shape[0], 8)

    def forward(self, rgb: torch.Tensor, weight_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid_mask = self._valid_mask(rgb)
        if weight_mask is not None:
            weight_mask = F.interpolate(weight_mask, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            weight_mask = weight_mask.clamp_min(0.0)
        rgb_stats = self._extract_single(rgb, valid_mask, weight_mask)
        edge_stats = self._extract_single(_sobel_magnitude(rgb), valid_mask, weight_mask)
        return torch.cat([rgb_stats, edge_stats], dim=1)


class EPCCFeatureMLP(nn.Module):
    def __init__(
        self,
        in_features: int = 16,
        hidden_features: int = 16,
        out_features: int = 2,
        layer_num: int = 5,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.first_layer = nn.Sequential(nn.Linear(in_features, hidden_features), nn.LeakyReLU())
        self.hidden_layer = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_features, hidden_features), nn.LeakyReLU()) for _ in range(layer_num)]
        )
        self.last_layer = nn.Linear(hidden_features, out_features)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.first_layer(features)
        for layer in self.hidden_layer:
            x = layer(x)
        rg_bg = F.softplus(self.last_layer(x)) + self.eps
        ones = torch.ones_like(rg_bg[:, 0:1])
        white_point = torch.cat([rg_bg[:, 0:1], ones, rg_bg[:, 1:2]], dim=1)
        return F.normalize(white_point, p=2, dim=1, eps=self.eps)


class PCACodebookColorConstancyV4(nn.Module):
    def __init__(
        self,
        ms_in_channels: int = 9,
        rgb_in_channels: int = 3,
        patch_size: int = 32,
        codebook_size: int = 16,
        basis_rank: int = 4,
        hidden_channels: int = 32,
        unet_base_channels: int = 32,
        epcc_hidden_features: int = 16,
        epcc_layer_num: int = 5,
        eps: float = 1e-6,
    ):
        super().__init__()
        if rgb_in_channels != 3:
            raise ValueError("PCACodebookColorConstancyV4 expects 3-channel RGB input.")
        self.patch_size = patch_size
        self.eps = eps
        patch_feature_channels = ms_in_channels * patch_size * patch_size
        self.reflectance_codebook = ReflectanceCodebook(
            in_channels=patch_feature_channels,
            codebook_size=codebook_size,
            basis_rank=basis_rank,
            hidden_channels=hidden_channels,
        )
        self.ms_illum_branch = SpectralIlluminationNet(
            in_channels=ms_in_channels + ms_in_channels,
            base_channels=unet_base_channels,
        )
        self.conf_branch = MSConfidenceNet(
            in_channels=ms_in_channels + 2,
            hidden_channels=hidden_channels,
        )
        self.rgb_statistics = EPCCStatistics(eps=eps)
        self.rgb_mlp = EPCCFeatureMLP(
            in_features=16,
            hidden_features=epcc_hidden_features,
            layer_num=epcc_layer_num,
            eps=eps,
        )
        self.camera_projection = CameraProjection()

    def _aggregate_global_ms_illum(self, illum_map_ms: torch.Tensor, patch_conf: torch.Tensor) -> torch.Tensor:
        patch_illum = F.avg_pool2d(illum_map_ms, kernel_size=self.patch_size, stride=self.patch_size)
        weights = patch_conf / patch_conf.sum(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        return (patch_illum * weights).sum(dim=(2, 3))

    def _project_ms_white_point(self, global_ms_illum: torch.Tensor, camera_matrix: torch.Tensor) -> torch.Tensor:
        projected = global_ms_illum @ camera_matrix.t()
        return F.normalize(projected, p=2, dim=1, eps=self.eps)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        patch_data = build_patch_ms_features(ms=ms, patch_size=self.patch_size, eps=self.eps)
        codebook_outputs = self.reflectance_codebook(patch_data["patch_features"])
        reflectance_map = broadcast_patch_tensor(codebook_outputs["reflectance_patch"], patch_size=self.patch_size)

        illum_features = torch.cat([ms, reflectance_map], dim=1)
        illum_map_ms = self.ms_illum_branch(illum_features)

        residual = (illum_map_ms * reflectance_map - ms).pow(2).mean(dim=1, keepdim=True)
        patch_recon_error = F.avg_pool2d(residual, kernel_size=self.patch_size, stride=self.patch_size)
        conf_features = torch.cat(
            [patch_data["patch_ms"], codebook_outputs["code_distances"], patch_recon_error],
            dim=1,
        )
        patch_conf = self.conf_branch(conf_features)
        conf_map = broadcast_patch_tensor(patch_conf, patch_size=self.patch_size)

        rgb_feature_weighted = self.rgb_statistics(rgb, weight_mask=conf_map)
        rgb_feature = rgb_feature_weighted
        white_point = self.rgb_mlp(rgb_feature)

        camera_matrix = self.camera_projection()
        global_ms_illum = self._aggregate_global_ms_illum(illum_map_ms, patch_conf)
        projected_ms_white_point = self._project_ms_white_point(global_ms_illum, camera_matrix)
        batch_size = rgb.shape[0]
        camera_matrix_batch = camera_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        basis_vectors_batch = codebook_outputs["basis_vectors"].unsqueeze(0).expand(batch_size, -1, -1)
        r_mean_batch = codebook_outputs["r_mean"].unsqueeze(0).expand(batch_size, -1)

        return {
            "patch_ms": patch_data["patch_ms"],
            "patch_features": patch_data["patch_features"],
            "reflectance_patch": codebook_outputs["reflectance_patch"],
            "reflectance_map": reflectance_map,
            "illum_map_ms": illum_map_ms,
            "patch_conf": patch_conf,
            "conf_map": conf_map,
            "rgb_feature_weighted": rgb_feature_weighted,
            "rgb_feature": rgb_feature,
            "white_point": white_point,
            "projected_ms_white_point": projected_ms_white_point,
            "global_ms_illum": global_ms_illum,
            "camera_matrix": camera_matrix_batch,
            "vq_loss": codebook_outputs["vq_loss"],
            "selected_code_indices": codebook_outputs["selected_code_indices"],
            "selected_code_weights": codebook_outputs["selected_code_weights"],
            "basis_vectors": basis_vectors_batch,
            "r_mean": r_mean_batch,
        }
