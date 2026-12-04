"""UV and linear-luminance input for V6 C/D relations."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v5" / "common"))
from uv_residual import pixel_uv


def pixel_uv_luminance(rgb, color_space="srgb"):
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        x = rgb.float()
        linear = torch.where(x <= .04045, x / 12.92,
                             ((x + .055) / 1.055).clamp_min(0).pow(2.4))
        luminance = linear.mean(dim=1, keepdim=True)
        return torch.cat((pixel_uv(rgb, color_space), luminance), dim=1)
