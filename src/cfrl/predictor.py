
"""Prediction interface for the pretrained ResNet50 classifier.

The module loads the trained ResNet50 and provides class probabilities
for RGB images. It also applies the same ImageNet normalization used
during classifier training.

Class:
- ResNetPredictor: load the classifier and predict image probabilities.
"""

from pathlib import Path

import numpy as np
import torch

from src.config import PREDICTOR_DEVICE, IMAGE_SIZE
from src.models import ResNet50Classifier


class ResNetPredictor:
    """Load ResNet50 and provide predictions for batches of RGB images.

    Input: NHWC images with values in [0, 1].
    Output: class probabilities in the order fake, real.
    """

    def __init__(self, checkpoint_path, device=PREDICTOR_DEVICE):
        """Load the pretrained architecture and its saved weights."""

        checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.model = ResNet50Classifier(pretrained=False)

        # Load weights on CPU before moving the model to the selected device.
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        # ImageNet normalization.
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).view(1, 3, 1, 1)

    def __call__(self, X):
        """Return fake and real probabilities for a batch of images."""

        X = np.asarray(X, dtype=np.float32)

        if X.ndim == 3:
            X = X[None]

        expected_shape = (IMAGE_SIZE, IMAGE_SIZE, 3)

        if X.ndim != 4 or X.shape[1:] != expected_shape:
            raise ValueError(f"Invalid image shape: {X.shape}")

        if len(X) == 0 or not np.isfinite(X).all():
            raise ValueError("Input images are empty or contain invalid values.")

        if X.min() < 0 or X.max() > 1:
            raise ValueError("Input images must have values in [0, 1].")

        # Convert NHWC images to PyTorch NCHW format.
        x = torch.from_numpy(
            np.ascontiguousarray(X)
        ).permute(0, 3, 1, 2).to(self.device)

        x = (x - self.mean) / self.std

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(x), dim=1)

        return probabilities.cpu().numpy()