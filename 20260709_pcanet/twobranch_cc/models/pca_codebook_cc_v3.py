from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.common import aggregate_white_point
from twobranch_cc.models.ms_conf_branch import MSConfidenceNet
from twobranch_cc.models.pca_codebook_cc import (
    CameraProjection,
    PositiveRGBIllumNet,
    ReflectanceCodebook,
    SpectralIlluminationNet,
    broadcast_patch_tensor,
    build_patch_ms_features,
)


def build_patch_mean_ratio_features(
    ms: torch.Tensor,
    patch_ms: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    global_mean = ms.mean(dim=(2, 3), keepdim=True)
    return patch_ms / global_mean.clamp_min(eps)


class PCACodebookColorConstancyV3(nn.Module):
    def __init__(
        self,
        ms_in_channels: int = 9,
        rgb_in_channels: int = 3,
        patch_size: int = 32,
        codebook_size: int = 16,
        basis_rank: int = 4,
        hidden_channels: int = 32,
        unet_base_channels: int = 32,
        eps: float = 1e-6,
    ):
        super().__init__()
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
        self.rgb_branch = PositiveRGBIllumNet(
            in_channels=rgb_in_channels,
            base_channels=unet_base_channels,
            out_channels=3,
            eps=eps,
        )
        self.conf_branch = MSConfidenceNet(
            in_channels=ms_in_channels + ms_in_channels + 2,
            hidden_channels=hidden_channels,
        )
        self.camera_projection = CameraProjection()

    def _aggregate_global_ms_illum(self, illum_map_ms: torch.Tensor, patch_conf: torch.Tensor) -> torch.Tensor:
        patch_illum = F.avg_pool2d(illum_map_ms, kernel_size=self.patch_size, stride=self.patch_size)
        weights = patch_conf / (patch_conf.sum(dim=(2, 3), keepdim=True) + self.eps)
        return (patch_illum * weights).sum(dim=(2, 3))

    def _project_ms_white_point(self, global_ms_illum: torch.Tensor, camera_matrix: torch.Tensor) -> torch.Tensor:
        projected = global_ms_illum @ camera_matrix.t()
        return F.normalize(projected, p=2, dim=1, eps=self.eps)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        patch_data = build_patch_ms_features(ms=ms, patch_size=self.patch_size, eps=self.eps)
        patch_mean_ratio = build_patch_mean_ratio_features(ms=ms, patch_ms=patch_data["patch_ms"], eps=self.eps)
        codebook_outputs = self.reflectance_codebook(patch_data["patch_features"])
        reflectance_map = broadcast_patch_tensor(codebook_outputs["reflectance_patch"], patch_size=self.patch_size)

        illum_features = torch.cat([ms, reflectance_map], dim=1)
        illum_map_ms = self.ms_illum_branch(illum_features)

        residual = (illum_map_ms * reflectance_map - ms).pow(2).mean(dim=1, keepdim=True)
        patch_recon_error = F.avg_pool2d(residual, kernel_size=self.patch_size, stride=self.patch_size)
        conf_features = torch.cat(
            [patch_data["patch_ms"], patch_mean_ratio, codebook_outputs["code_distances"], patch_recon_error],
            dim=1,
        )
        patch_conf = self.conf_branch(conf_features)
        conf_map = broadcast_patch_tensor(patch_conf, patch_size=self.patch_size)

        local_illum_rgb = self.rgb_branch(rgb)
        white_point = aggregate_white_point(local_illum_rgb, conf_map, eps=self.eps)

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
            "patch_mean_ratio": patch_mean_ratio,
            "reflectance_patch": codebook_outputs["reflectance_patch"],
            "reflectance_map": reflectance_map,
            "illum_map_ms": illum_map_ms,
            "patch_conf": patch_conf,
            "conf_map": conf_map,
            "local_illum_rgb": local_illum_rgb,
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
