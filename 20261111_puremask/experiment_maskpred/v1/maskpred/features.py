"""Color features for filtered, normalized sRGB or Display P3 RGB tensors."""
import torch
from torch import nn
from torch.nn import functional as F


def rgb_luma(rgb, color_space="srgb"):
    """Compute the experiment's validity luminance in the declared RGB space."""
    x = rgb.float()
    if color_space == "srgb":
        # Preserve the original encoded BT.601 validity behavior.
        return x[:, 1:2] + .299 * (x[:, 0:1] - x[:, 1:2]) + .114 * (x[:, 2:3] - x[:, 1:2])
    if color_space == "display_p3":
        linear = display_rgb_to_linear(x)
        return 0.22897456 * linear[:, 0:1] + 0.69173852 * linear[:, 1:2] + 0.07928691 * linear[:, 2:3]
    raise ValueError(f"Unsupported input color space: {color_space}")


def valid_pixels(rgb, color_space="srgb"):
    y = rgb_luma(rgb, color_space)
    return (y >= .02) & (y <= .98)


def display_rgb_to_linear(rgb):
    """Invert the shared sRGB/Display P3 transfer curve on encoded RGB."""
    return torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))


class RGBHistogram(nn.Module):
    """Sliding RGB channel histograms, concatenated and jointly L1 normalized, plus support."""
    def __init__(self, bins=32, window=16, stride=4, color_space="srgb"):
        super().__init__()
        if bins < 2 or stride < 1 or window < stride or (window-stride) % 2:
            raise ValueError('Invalid histogram geometry')
        if color_space not in {"srgb", "display_p3"}:
            raise ValueError(f"Unsupported input color space: {color_space}")
        self.bins, self.window, self.stride = bins, window, stride
        self.color_space = color_space

    def forward(self, rgb):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb = rgb.float()
            weight = valid_pixels(rgb, self.color_space).float()
            pad = (self.window-self.stride)//2
            support = F.avg_pool2d(weight, self.window, self.stride, pad, count_include_pad=True)
            labels = (rgb*self.bins).floor().long().clamp(0, self.bins-1)
            hist = []
            for channel in range(3):
                for start in range(0, self.bins, 8):
                    ids = torch.arange(start, min(start+8, self.bins), device=rgb.device)
                    counts = (labels[:, channel:channel+1] == ids[None,:,None,None]).float()*weight
                    pooled = F.avg_pool2d(counts, self.window, self.stride, pad, count_include_pad=True)
                    hist.append(pooled/(3*support).clamp_min(1e-8))
            return torch.cat(hist+[support], dim=1)


class LogChroma(nn.Module):
    """Raw log(R/G), log(B/G) from linearized display RGB, retaining coordinates.

    The 20260709 reference uses log(G/R), log(G/B); the sign here follows
    this experiment's explicitly specified R/G and B/G convention.
    """
    def __init__(self, color_space="srgb"):
        super().__init__()
        if color_space not in {"srgb", "display_p3"}:
            raise ValueError(f"Unsupported input color space: {color_space}")
        self.color_space = color_space

    def forward(self, rgb):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb = rgb.float()
            valid = valid_pixels(rgb, self.color_space)
            log = (display_rgb_to_linear(rgb)+1e-9).log()
            uv = torch.cat((log[:,0:1]-log[:,1:2], log[:,2:3]-log[:,1:2]), 1)
            return uv.masked_fill(~valid, 0.), valid
