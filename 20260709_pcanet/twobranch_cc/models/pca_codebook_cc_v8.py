from __future__ import annotations

import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.init as init
from torch.nn import functional as F
from torch.utils import model_zoo

from twobranch_cc.models.pca_codebook_cc_v4 import EPCCStatistics
from twobranch_cc.models.pca_codebook_cc_v6 import AuxiliaryDirectionHead


class Fire(nn.Module):
    def __init__(self, inplanes: int, squeeze_planes: int, expand1x1_planes: int, expand3x3_planes: int):
        super().__init__()
        self.squeeze = nn.Conv2d(inplanes, squeeze_planes, kernel_size=1)
        self.squeeze_activation = nn.ReLU(inplace=True)
        self.expand1x1 = nn.Conv2d(squeeze_planes, expand1x1_planes, kernel_size=1)
        self.expand1x1_activation = nn.ReLU(inplace=True)
        self.expand3x3 = nn.Conv2d(squeeze_planes, expand3x3_planes, kernel_size=3, padding=1)
        self.expand3x3_activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.squeeze_activation(self.squeeze(x))
        return torch.cat(
            [
                self.expand1x1_activation(self.expand1x1(x)),
                self.expand3x3_activation(self.expand3x3(x)),
            ],
            dim=1,
        )


class SqueezeNet(nn.Module):
    def __init__(self, version: float = 1.1, num_classes: int = 1000):
        super().__init__()
        self.num_classes = num_classes

        if version == 1.0:
            self.features = nn.Sequential(
                nn.Conv2d(3, 96, kernel_size=7, stride=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                Fire(96, 16, 64, 64),
                Fire(128, 16, 64, 64),
                Fire(128, 32, 128, 128),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                Fire(256, 32, 128, 128),
                Fire(256, 48, 192, 192),
                Fire(384, 48, 192, 192),
                Fire(384, 64, 256, 256),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                Fire(512, 64, 256, 256),
            )
        elif version == 1.1:
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, stride=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                Fire(64, 16, 64, 64),
                Fire(128, 16, 64, 64),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                Fire(128, 32, 128, 128),
                Fire(256, 32, 128, 128),
                nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
                Fire(256, 48, 192, 192),
                Fire(384, 48, 192, 192),
                Fire(384, 64, 256, 256),
                Fire(512, 64, 256, 256),
            )
        else:
            raise ValueError(f"Unsupported SqueezeNet version {version}: 1.0 or 1.1 expected")

        final_conv = nn.Conv2d(512, self.num_classes, kernel_size=1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            final_conv,
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                if module is final_conv:
                    init.normal_(module.weight, mean=0.0, std=0.01)
                else:
                    init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x.view(x.size(0), self.num_classes)


class SqueezeNetLoader:
    MODEL_URLS = {
        1.0: "https://download.pytorch.org/models/squeezenet1_0-a815701f.pth",
        1.1: "https://download.pytorch.org/models/squeezenet1_1-f364aa15.pth",
    }
    LOCAL_PRETRAINED_PATHS = {
        1.0: [
            os.path.join(
                "/mnt/d/nuoqi/fc4-pytorch/assets/pretrained/hub/checkpoints",
                "squeezenet1_0-a815701f.pth",
            ),
        ],
        1.1: [
            os.path.join(
                "/mnt/d/nuoqi/fc4-pytorch/assets/pretrained/hub/checkpoints",
                "squeezenet1_1-f364aa15.pth",
            ),
        ],
    }

    def __init__(self, version: float = 1.1):
        self._version = version
        self._model = SqueezeNet(self._version)

    def load(self, pretrained: bool = False) -> SqueezeNet:
        if pretrained:
            for local_path in self.LOCAL_PRETRAINED_PATHS.get(self._version, []):
                if os.path.exists(local_path):
                    self._model.load_state_dict(torch.load(local_path, map_location="cpu", weights_only=False))
                    return self._model
            os.environ["TORCH_HOME"] = os.path.join("assets", "pretrained")
            self._model.load_state_dict(model_zoo.load_url(self.MODEL_URLS[self._version]))
        return self._model


class FC4BaseBranch(nn.Module):
    def __init__(self, squeezenet_version: float = 1.1, confidence_weighted_pooling: bool = True):
        super().__init__()
        self.confidence_weighted_pooling = confidence_weighted_pooling
        squeezenet = SqueezeNetLoader(squeezenet_version).load(pretrained=True)
        self.backbone = nn.Sequential(*list(squeezenet.children())[0][:12])
        self.final_convs = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=1, ceil_mode=True),
            nn.Conv2d(512, 64, kernel_size=6, stride=1, padding=3),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Conv2d(64, 4 if confidence_weighted_pooling else 3, kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone(x)
        out = self.final_convs(feature_map)
        if self.confidence_weighted_pooling:
            rgb = F.normalize(out[:, :3, :, :], dim=1)
            confidence = out[:, 3:4, :, :]
            return F.normalize(torch.sum(torch.sum(rgb * confidence, dim=2), dim=2), dim=1)
        return F.normalize(torch.sum(torch.sum(out, dim=2), dim=2), dim=1)


class PCACodebookColorConstancyV8(nn.Module):
    def __init__(
        self,
        aux_hidden_features: int = 16,
        aux_layer_num: int = 2,
        squeezenet_version: float = 1.1,
        confidence_weighted_pooling: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.base_branch = FC4BaseBranch(
            squeezenet_version=squeezenet_version,
            confidence_weighted_pooling=confidence_weighted_pooling,
        )
        self.rgb_statistics = EPCCStatistics(eps=eps)
        self.aux_head = AuxiliaryDirectionHead(
            in_features=16,
            hidden_features=aux_hidden_features,
            layer_num=aux_layer_num,
            eps=eps,
        )

    def _build_valid_mask(self, rgb: torch.Tensor) -> torch.Tensor:
        bright_enough = rgb.mean(dim=1, keepdim=True) > 0.02
        unsaturated = torch.all(rgb < 0.98, dim=1, keepdim=True)
        return (bright_enough & unsaturated).to(dtype=rgb.dtype)

    def forward(self, rgb: torch.Tensor, ms: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        del ms
        input_mask = self._build_valid_mask(rgb)
        rgb_masked = rgb * input_mask
        white_point_base = self.base_branch(rgb_masked)
        aux_feature = self.rgb_statistics(rgb_masked)
        white_point_aux, alpha = self.aux_head(aux_feature)
        white_point = F.normalize((1.0 - alpha) * white_point_base + alpha * white_point_aux, p=2, dim=1, eps=self.eps)
        return {
            "input_mask": input_mask,
            "rgb_masked": rgb_masked,
            "aux_feature": aux_feature,
            "white_point_base": white_point_base,
            "white_point_aux": white_point_aux,
            "alpha": alpha,
            "white_point": white_point,
        }
