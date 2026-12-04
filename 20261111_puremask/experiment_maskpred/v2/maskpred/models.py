"""Native-size residual U-Nets; fusion has two encoders and one decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from .features import LogChroma, RGBHistogram, valid_pixels

ARCHITECTURE_REVISION = 'v2_rgb_mean_max_validity'


def groups(channels):
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                  nn.GroupNorm(groups(cout), cout), nn.ReLU(),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                  nn.GroupNorm(groups(cout), cout))
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, cin, widths, hist_channels=0):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualBlock(cin if i == 0 else widths[i-1], w)
                                     for i, w in enumerate(widths)])
        self.hist_fuse = nn.Conv2d(widths[2] + hist_channels, widths[2], 1) if hist_channels else None
    def forward(self, x, hist=None):
        out = []
        for i, block in enumerate(self.blocks):
            if i:
                x = F.avg_pool2d(x, 2)
            x = block(x)
            if i == 2 and self.hist_fuse is not None:
                h = F.interpolate(hist, size=x.shape[-2:], mode='bilinear', align_corners=False)
                x = x + self.hist_fuse(torch.cat((x, h), 1))
            out.append(x)
        return out


class MaskPredictor(nn.Module):
    def __init__(self, variant, width=24, hist_bins=32, hist_window=16, hist_stride=4,
                 input_color_space='srgb'):
        super().__init__()
        if variant not in ('rgb', 'uv', 'rgb_uv'):
            raise ValueError(variant)
        self.variant = variant
        self.input_color_space = input_color_space
        widths = [width * 2**i for i in range(4)]
        self.uv_features = LogChroma(input_color_space) if variant != 'rgb' else None
        self.rgb_encoder = Encoder(4, widths, 16) if variant != 'uv' else None
        self.rgb_hist = RGBHistogram(hist_bins, hist_window, hist_stride, input_color_space)
        self.rgb_hist_encoder = nn.Sequential(nn.Conv2d(3*hist_bins+1, 16, 1), nn.ReLU()) if variant != 'uv' else None
        self.uv_encoder = Encoder(3, widths, 16) if variant != 'rgb' else None
        self.hist_encoder = nn.Sequential(nn.Conv2d(3*hist_bins+1, 16, 1), nn.ReLU()) if self.uv_features else None
        self.fuse = nn.ModuleList([nn.Conv2d(w*2, w, 1) for w in widths]) if variant == 'rgb_uv' else None
        self.decoder = nn.ModuleList([ResidualBlock(widths[i+1] + widths[i], widths[i]) for i in (2, 1, 0)])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, rgb):
        valid = valid_pixels(rgb, self.input_color_space)
        rgb = rgb.masked_fill(~valid, 0.)
        rgb_hist = self.rgb_hist(rgb, valid)
        a = None
        if self.rgb_encoder:
            hist = self.rgb_hist_encoder(rgb_hist)
            centered = ((rgb-.5)*2).masked_fill(~valid, 0.)
            a = self.rgb_encoder(torch.cat((centered, valid.float()), 1), hist)
        b = None
        if self.uv_encoder:
            uv, _ = self.uv_features(rgb)
            b = self.uv_encoder(torch.cat((uv, valid.float()), 1), self.hist_encoder(rgb_hist))
        feats = [layer(torch.cat((x, y), 1)) for layer, x, y in zip(self.fuse, a, b)] if self.fuse else (a if a is not None else b)
        x = feats[-1]
        for block, skip in zip(self.decoder, reversed(feats[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat((x, skip), 1))
        return self.head(x)
