"""Backbone definitions and hierarchical feature extraction interfaces."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models

HFF_STAGE_NAMES: Tuple[str, str, str, str, str] = (
    "maxpool",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
)


def load_resnet50_frozen(num_classes: int = 100, device: torch.device | None = None) -> nn.Module:
    """Load ResNet-50 with a flattened 7x7 FC classifier and frozen backbone."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.avgpool = nn.Sequential()
    model.fc = nn.Linear(2048 * 7 * 7, num_classes)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc")
    return model.to(device)


def extract_hierarchical_features(
    model: nn.Module,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract the five hierarchical ResNet-50 feature stages used by HFF.

    Returns:
        Five feature tensors in stage order:
        ``(maxpool, layer1, layer2, layer3, layer4)``, matching ``(w1..w5)``.
    """
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    feat_maxpool = model.maxpool(x)
    feat_layer1 = model.layer1(feat_maxpool)
    feat_layer2 = model.layer2(feat_layer1)
    feat_layer3 = model.layer3(feat_layer2)
    feat_layer4 = model.layer4(feat_layer3)
    return feat_maxpool, feat_layer1, feat_layer2, feat_layer3, feat_layer4


def compute_conv_checksum(model: nn.Module) -> float:
    """Compute a checksum over convolutional weights to verify backbone freezing."""
    checksum = 0.0
    for name, param in model.named_parameters():
        if "conv" in name:
            checksum += float(param.detach().sum().item())
    return checksum


def Resnet50(
    pool: bool = False,
    num_classes: int = 100,
    device: torch.device | None = None,
) -> nn.Module:
    """Compatibility wrapper for the original project API."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    if pool:
        model.fc = nn.Linear(2048, num_classes)
    else:
        model.avgpool = nn.Sequential()
        model.fc = nn.Linear(2048 * 7 * 7, num_classes)
    return model.to(device)
