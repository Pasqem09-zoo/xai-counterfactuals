
"""
Prediction interface for the pretrained ResNet50 classifier.
"""

import numpy as np
import torch

from src.config import CHECKPOINT_PATH, DEVICE, IMAGE_SIZE
from src.models import ResNet50Classifier


class ResNetPredictor:
    """
    Load the pretrained ResNet50 and expose a NumPy prediction interface.

    Input:
        Images in NHWC format, RGB, values in [0, 1].

    Output:
        Class probabilities in the order defined by CLASS_NAMES.
    """

    def __init__(self, checkpoint_path=CHECKPOINT_PATH, device=DEVICE):

        self.device = torch.device(device)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"ResNet50 checkpoint not found: {checkpoint_path}"
            )

        # Reconstruct the existing architecture and load trained weights
        self.model = ResNet50Classifier(pretrained=False)

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",         # riguarda esclusivamente il caricamento temporaneo dei pesi in memoria
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        # ImageNet normalization
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=self.device
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=self.device
        ).view(1, 3, 1, 1)

    def __call__(self, X):
        """Return class probabilities for a batch of images."""

        X = np.asarray(X, dtype=np.float32)

        if X.ndim == 3:
            X = X[None]

        expected_shape = (IMAGE_SIZE, IMAGE_SIZE, 3)

        if X.ndim != 4 or X.shape[1:] != expected_shape:
            raise ValueError(
                f"Expected input shape (N, {IMAGE_SIZE}, "
                f"{IMAGE_SIZE}, 3), received {X.shape}"
            )

        if not np.isfinite(X).all():
            raise ValueError("Input images contain non-finite values.")

        if X.min() < 0 or X.max() > 1:
            raise ValueError("Input images must have values in [0, 1].")

        # NHWC -> NCHW
        x = torch.from_numpy(
            np.ascontiguousarray(X)
        ).permute(0, 3, 1, 2).to(self.device)

        # Apply the same normalization used during training
        x = (x - self.mean) / self.std

        with torch.inference_mode():
            logits = self.model(x)
            probabilities = torch.softmax(logits, dim=1)

        return probabilities.cpu().numpy()
