from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.common import aggregate_white_point
from twobranch_cc.models.ms_conf_branch import MSConfidenceNet
from twobranch_cc.models.unet_blocks import ConvBlock, DownBlock, UpBlock


def build_patch_ms_features(
    ms: torch.Tensor,
    patch_size: int = 32,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    del eps
    batch_size, channels, height, width = ms.shape
    patch_rows = height // patch_size
    patch_cols = width // patch_size
    patch_ms = F.avg_pool2d(ms, kernel_size=patch_size, stride=patch_size)
    patch_features = F.unfold(ms, kernel_size=patch_size, stride=patch_size)
    patch_features = patch_features.reshape(batch_size, channels * patch_size * patch_size, patch_rows, patch_cols)
    return {
        "patch_ms": patch_ms,
        "patch_features": patch_features,
    }


def broadcast_patch_tensor(patch_tensor: torch.Tensor, patch_size: int) -> torch.Tensor:
    return patch_tensor.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)


class PositiveRGBIllumNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32, out_channels: int = 3, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.stem = ConvBlock(in_channels, base_channels)
        self.down1 = DownBlock(base_channels, base_channels * 2)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4)
        self.bottleneck = DownBlock(base_channels * 4, base_channels * 8)
        self.up1 = UpBlock(base_channels * 8, base_channels * 4, base_channels * 4)
        self.up2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.up3 = UpBlock(base_channels * 2, base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(rgb)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        bottleneck = self.bottleneck(s3)
        x = self.up1(bottleneck, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        illum = F.softplus(self.head(x))
        return F.normalize(illum, p=2, dim=1, eps=self.eps)


class SpectralIlluminationNet(nn.Module):
    def __init__(self, in_channels: int = 18, base_channels: int = 32):
        super().__init__()
        self.stem = ConvBlock(in_channels, base_channels)
        self.down1 = DownBlock(base_channels, base_channels * 2)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4)
        self.bottleneck = DownBlock(base_channels * 4, base_channels * 8)
        self.up1 = UpBlock(base_channels * 8, base_channels * 4, base_channels * 4)
        self.up2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.up3 = UpBlock(base_channels * 2, base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, 9, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(features)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        bottleneck = self.bottleneck(s3)
        x = self.up1(bottleneck, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        return F.softplus(self.head(x))


class ReflectanceCodebook(nn.Module):
    def __init__(
        self,
        in_channels: int,
        codebook_size: int,
        basis_rank: int,
        hidden_channels: int = 32,
        commitment_beta: float = 0.25,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.basis_rank = basis_rank
        self.commitment_beta = commitment_beta
        self.code_dim = basis_rank

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, self.code_dim, kernel_size=1),
        )
        self.r_mean_logits = nn.Parameter(torch.zeros(9))
        self.basis_vectors = nn.Parameter(torch.randn(9, basis_rank) * 0.05)
        self.codebook = nn.Parameter(torch.randn(codebook_size, self.code_dim) * 0.05)

    def forward(self, patch_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, _, patch_rows, patch_cols = patch_features.shape
        latent = self.encoder(patch_features)
        latent_flat = latent.permute(0, 2, 3, 1).reshape(-1, self.code_dim)

        distances = (
            latent_flat.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * latent_flat @ self.codebook.t()
            + self.codebook.pow(2).sum(dim=1, keepdim=True).t()
        )
        selected_code_indices = torch.argmin(distances, dim=1)
        selected_codes = self.codebook.index_select(0, selected_code_indices)

        vq_loss = F.mse_loss(latent_flat.detach(), selected_codes) + self.commitment_beta * F.mse_loss(
            latent_flat, selected_codes.detach()
        )
        quantized = latent_flat + (selected_codes - latent_flat).detach()
        centered_basis = self.basis_vectors - self.basis_vectors.mean(dim=0, keepdim=True)
        reflectance_logits = self.r_mean_logits.unsqueeze(0) + torch.einsum("cr,nr->nc", centered_basis, quantized)
        reflectance_patch = torch.sigmoid(reflectance_logits).reshape(batch_size, patch_rows, patch_cols, 9)
        reflectance_patch = reflectance_patch.permute(0, 3, 1, 2).contiguous()

        code_distances = distances.gather(1, selected_code_indices.unsqueeze(1)).reshape(batch_size, 1, patch_rows, patch_cols)
        selected_code_indices = selected_code_indices.reshape(batch_size, patch_rows, patch_cols)
        selected_code_weights = quantized.reshape(batch_size, patch_rows, patch_cols, self.basis_rank)
        selected_code_weights = selected_code_weights.permute(0, 3, 1, 2).contiguous()

        return {
            "reflectance_patch": reflectance_patch,
            "vq_loss": vq_loss,
            "code_distances": code_distances,
            "selected_code_indices": selected_code_indices,
            "selected_code_weights": selected_code_weights,
            "basis_vectors": centered_basis,
            "r_mean": torch.sigmoid(self.r_mean_logits),
        }


class CameraProjection(nn.Module):
    def __init__(self):
        super().__init__()
        init_matrix = torch.full((3, 9), 1.0 / 3.0)
        self.raw_matrix = nn.Parameter(init_matrix)

    def forward(self) -> torch.Tensor:
        positive = F.softplus(self.raw_matrix)
        return positive / (torch.norm(positive, dim=1, keepdim=True) + 1e-6)


class PCACodebookColorConstancy(nn.Module):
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
            in_channels=ms_in_channels + 2,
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
