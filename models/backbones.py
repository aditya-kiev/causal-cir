"""Backbone factory: ResNet-18, ResNet-50, small CNN (aka legacy "tiny_vit").

Each backbone outputs a 1D feature vector (before the classification head).
"""

import warnings
import torch.nn as nn
from torchvision.models import (
    resnet18, resnet50,
    ResNet18_Weights, ResNet50_Weights,
)


class _SmallCNN(nn.Module):
    """Small CNN backbone for low-resolution inputs (e.g. Colored MNIST 32px).

    Historically named ``_TinyViT`` even though it is a plain convnet, which
    made the backbone catalogue confusing (the config advertises "small_cnn",
    but only "tiny_vit" was accepted). ``_SmallCNN`` is the canonical name;
    ``_TinyViT`` is kept as an alias so existing code keeps working.

    TODO: replace with a proper lightweight ViT (e.g. timm ViT-tiny).
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self._net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self._out_dim = 128

    def forward(self, x):
        return self._net(x)

    @property
    def out_dim(self):
        return self._out_dim


# Legacy alias: the class was called _TinyViT before the rename to _SmallCNN.
_TinyViT = _SmallCNN

# Accepted names for the small CNN backbone. 'small_cnn' is canonical (it is
# the name advertised by TrainConfig.backbone in experiments/configs.py);
# 'cnn_small' is the audit's suggested spelling and 'tiny_vit' the pre-rename
# name — both kept as aliases so no caller breaks.
_SMALL_CNN_NAMES = ("small_cnn", "cnn_small", "tiny_vit")


def get_backbone(
    name: str,
    in_channels: int = 3,
    img_size: int = 32,
    pretrained: bool = False,
    small_image_stem: bool = True,
) -> tuple:
    """Factory: returns (backbone, out_dim).

    ``name`` is one of: 'resnet18', 'resnet50', 'small_cnn'
    (aliases: 'cnn_small', 'tiny_vit').
    """
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        dim = model.fc.in_features
        if small_image_stem and img_size <= 64 and not pretrained:
            model.conv1 = nn.Conv2d(in_channels, 64, 3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
        model.fc = nn.Identity()
        return model, dim
    elif name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights)
        dim = model.fc.in_features
        if small_image_stem and img_size <= 64 and not pretrained:
            model.conv1 = nn.Conv2d(in_channels, 64, 3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
        model.fc = nn.Identity()
        return model, dim
    elif name in _SMALL_CNN_NAMES:
        if name == "tiny_vit":
            warnings.warn("tiny_vit is deprecated; use small_cnn", DeprecationWarning, stacklevel=2)
        net = _SmallCNN(in_channels=in_channels)
        return net, net.out_dim
    else:
        raise ValueError(f"Unknown backbone '{name}'")
