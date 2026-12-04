"""Color features for filtered, normalized sRGB or Display P3 RGB tensors."""
import torch
from torch import nn
from torch.nn import functional as F


def valid_pixels(rgb, color_space="srgb"):
    """Keep each image's brightest 98% below the absolute mean-brightness ceiling."""
    x = rgb.float()
    mean_rgb = x.mean(dim=1, keepdim=True)
    batch, _, height, width = mean_rgb.shape
    flat = mean_rgb.reshape(batch, -1)
    dark_count = int(flat.shape[1] * 0.02)
    valid = torch.ones_like(flat, dtype=torch.bool)
    if dark_count:
        darkest = torch.argsort(flat, dim=1, stable=True)[:, :dark_count]
        valid.scatter_(1, darkest, False)
    valid &= flat < 0.98
    return valid.reshape(batch, 1, height, width)


def display_rgb_to_linear(rgb):
    """Invert the shared sRGB/Display P3 transfer curve on encoded RGB."""
    return torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))


class RGBHistogram(nn.Module):
    """Sliding RGB channel histograms, concatenated and jointly L1 normalized, plus support."""
    def __init__(self, bins=32, window=16, stride=4, color_space="srgb"):
        super().__init__()
        if bins < 2 or stride < 1 or window < stride or (window-stride) % 2:
            raise ValueError('Invalid histogram geometry')
        if color_space not in {"srgb", "display_p3", "linear_rgb"}:
            raise ValueError(f"Unsupported input color space: {color_space}")
        self.bins, self.window, self.stride = bins, window, stride
        self.color_space = color_space

    def forward(self, rgb, valid=None):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb = rgb.float()
            weight = (valid if valid is not None else valid_pixels(rgb, self.color_space)).float()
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
