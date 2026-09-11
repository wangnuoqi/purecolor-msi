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


class PCACodebookColorConstancyV5(nn.Module):
    def __init__(
        self,
        ms_in_channels: int = 9,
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
        self.conf_branch = MSConfidenceNet(
            in_channels=ms_in_channels + 2,
            hidden_channels=hidden_channels,
        )
        self.camera_projection = CameraProjection()

    def _aggregate_global_ms_illum(self, illum_map_ms: torch.Tensor, patch_conf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patch_illum = F.avg_pool2d(illum_map_ms, kernel_size=self.patch_size, stride=self.patch_size)
        weights = patch_conf / patch_conf.sum(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        global_ms_illum = (patch_illum * weights).sum(dim=(2, 3))
        return global_ms_illum, patch_illum

    def _project_ms_white_point(self, global_ms_illum: torch.Tensor, camera_matrix: torch.Tensor) -> torch.Tensor:
        projected = global_ms_illum @ camera_matrix.t()
        return F.normalize(projected, p=2, dim=1, eps=self.eps)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor) -> Dict[str, torch.Tensor]:
        del rgb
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

        camera_matrix = self.camera_projection()
        global_ms_illum, patch_illum_ms = self._aggregate_global_ms_illum(illum_map_ms, patch_conf)
        white_point = self._project_ms_white_point(global_ms_illum, camera_matrix)
        batch_size = ms.shape[0]
        camera_matrix_batch = camera_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        basis_vectors_batch = codebook_outputs["basis_vectors"].unsqueeze(0).expand(batch_size, -1, -1)
        r_mean_batch = codebook_outputs["r_mean"].unsqueeze(0).expand(batch_size, -1)

        return {
            "patch_ms": patch_data["patch_ms"],
            "patch_features": patch_data["patch_features"],
            "reflectance_patch": codebook_outputs["reflectance_patch"],
            "reflectance_map": reflectance_map,
            "illum_map_ms": illum_map_ms,
            "patch_illum_ms": patch_illum_ms,
            "patch_conf": patch_conf,
            "conf_map": conf_map,
            "white_point": white_point,
            "projected_ms_white_point": white_point,
            "global_ms_illum": global_ms_illum,
            "camera_matrix": camera_matrix_batch,
            "patch_recon_error": patch_recon_error,
            "vq_loss": codebook_outputs["vq_loss"],
            "selected_code_indices": codebook_outputs["selected_code_indices"],
            "selected_code_weights": codebook_outputs["selected_code_weights"],
            "basis_vectors": basis_vectors_batch,
            "r_mean": r_mean_batch,
        }
