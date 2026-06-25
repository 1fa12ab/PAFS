from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def load_resnet50_frozen(num_classes: int = 100, device: torch.device | None = None) -> nn.Module:
    """Load ResNet-50 with a flattened 7x7 FC classifier and frozen backbone."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.avgpool = nn.Sequential()
    model.fc = nn.Linear(2048 * 7 * 7, num_classes)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc")
    return model.to(device)


def extract_hierarchical_features(model: nn.Module, x: torch.Tensor):
    """Return initial/residual-stage features used by HFF.

    Stages: after maxpool, layer1, layer2, layer3, layer4.
    """
    features = []
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    features.append(x)
    x = model.layer1(x)
    features.append(x)
    x = model.layer2(x)
    features.append(x)
    x = model.layer3(x)
    features.append(x)
    x = model.layer4(x)
    features.append(x)
    return features



def Resnet50(pool: bool = False, num_classes: int = 100, device: torch.device | None = None) -> nn.Module:
    """Compatibility wrapper for the original project API.

    Args:
        pool: If False, remove avgpool and use a flattened 7x7 FC classifier,
            matching the experimental setting in the paper. If True, keep the
            standard ResNet average pooling and use a num_classes classifier.
        num_classes: Number of output classes.
        device: Optional torch device.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    if pool:
        model.fc = nn.Linear(2048, num_classes)
    else:
        model.avgpool = nn.Sequential()
        model.fc = nn.Linear(2048 * 7 * 7, num_classes)
    return model.to(device)
