import torch
from torch.nn import functional as F

from twobranch_cc.losses.angular import angular_loss


def project_ms_to_rgb(ms_image: torch.Tensor, camera_matrix: torch.Tensor) -> torch.Tensor:
    if camera_matrix.ndim == 2:
        return torch.einsum("ck,bkhw->bchw", camera_matrix, ms_image)
    if camera_matrix.ndim == 3:
        return torch.einsum("bck,bkhw->bchw", camera_matrix, ms_image)
    return torch.einsum("ck,bkhw->bchw", camera_matrix, ms_image)


def multispectral_reconstruction_loss(
    illum_map_ms: torch.Tensor,
    reflectance_map: torch.Tensor,
    ms: torch.Tensor,
) -> torch.Tensor:
    reconstruction = illum_map_ms * reflectance_map
    return F.mse_loss(reconstruction, ms)


def rgb_projection_reconstruction_loss(
    illum_map_ms: torch.Tensor,
    reflectance_map: torch.Tensor,
    rgb: torch.Tensor,
    camera_matrix: torch.Tensor,
) -> torch.Tensor:
    rgb_reconstruction = project_ms_to_rgb(illum_map_ms * reflectance_map, camera_matrix)
    return F.mse_loss(rgb_reconstruction, rgb)


def cross_illumination_loss(
    projected_ms_white_point: torch.Tensor,
    rgb_white_point: torch.Tensor,
) -> torch.Tensor:
    return angular_loss(projected_ms_white_point, rgb_white_point)
