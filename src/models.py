
"""ResNet models for real/fake image classification.

This module defines two pretrained ResNet architectures adapted
to binary classification.

Classes:
- ResNet18Classifier: ResNet18 with a new classification layer.
- ResNet50Classifier: ResNet50 with a new classification layer.

Both models use ImageNet pretrained weights and a dropout layer
before the final classification layer.
"""

import torch.nn as nn
from torchvision.models import (
    resnet18,
    resnet50,
    ResNet18_Weights,
    ResNet50_Weights,
)

from src.config import DROPOUT, NUM_CLASSES


class ResNet18Classifier(nn.Module):
    """ResNet18 pretrained on ImageNet for real/fake classification.

    The original classification layer is replaced with a dropout
    layer and a linear layer with NUM_CLASSES outputs.
    """

    def __init__(self, pretrained=True):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.model = resnet18(weights=weights)

        # Replace the original classification layer.
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=DROPOUT),
            nn.Linear(num_features, NUM_CLASSES)
        )

    def forward(self, x):
        """Return classification logits for each input image."""

        return self.model(x)


class ResNet50Classifier(nn.Module):
    """ResNet50 pretrained on ImageNet for real/fake classification.

    The original classification layer is replaced with a dropout
    layer and a linear layer with NUM_CLASSES outputs.
    """

    def __init__(self, pretrained=True):
        super().__init__()

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.model = resnet50(weights=weights)

        # Replace the original classification layer.
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=DROPOUT),
            nn.Linear(num_features, NUM_CLASSES)
        )

    def forward(self, x):
        """Return classification logits for each input image."""

        return self.model(x)