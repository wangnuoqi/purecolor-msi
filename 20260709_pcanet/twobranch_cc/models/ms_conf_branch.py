import torch
from torch import nn
from torch.nn import functional as F

from twobranch_cc.models.unet_blocks import ConvBlock, DownBlock, UpBlock


class MSConfidenceNet(nn.Module):
    def __init__(self, in_channels: int = 18, hidden_channels: int = 32):
        super().__init__()
        self.stem = ConvBlock(in_channels, hidden_channels)
        self.down = DownBlock(hidden_channels, hidden_channels * 2)
        self.up = UpBlock(hidden_channels * 2, hidden_channels, hidden_channels)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, ms_features: torch.Tensor) -> torch.Tensor:
        skip = self.stem(ms_features)
        bottleneck = self.down(skip)
        decoded = self.up(bottleneck, skip)
        conf = F.softplus(self.head(decoded))
        conf_sum = conf.sum(dim=(2, 3), keepdim=True)
        return conf / (conf_sum + 1e-6)
