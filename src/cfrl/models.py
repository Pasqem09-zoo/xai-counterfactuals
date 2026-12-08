
"""
VAE models and latent-space normalization for CFRL.
"""

import numpy as np
import torch
import torch.nn as nn

from src.config import DEVICE
from diffusers import AutoencoderKL


# Stable Diffusion VAE latent representation
LATENT_SHAPE = (4, 28, 28)
LATENT_DIM = int(np.prod(LATENT_SHAPE))



def load_vae(model_name, device=DEVICE):
    """Load and freeze a pretrained AutoencoderKL."""

    vae = AutoencoderKL.from_pretrained(model_name)
    vae = vae.to(device).eval()
    vae.requires_grad_(False)

    return vae


class VAEEncoder(nn.Module):
    """Encode images into flattened VAE latent representations."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        z = self.vae.encode(x).latent_dist.mode()
        return z.flatten(start_dim=1)


class VAEDecoder(nn.Module):
    """Decode flattened latent representations into images."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z):
        z = z.reshape(-1, *LATENT_SHAPE)
        return self.vae.decode(z).sample


class NormalizedEncoder(nn.Module):
    """Encode images and normalize their latent representations."""

    def __init__(self, base_encoder, center, scale):
        super().__init__()

        center = torch.as_tensor(center, dtype=torch.float32).flatten()
        scale = torch.as_tensor(scale, dtype=torch.float32).flatten()

        if center.numel() != LATENT_DIM or scale.numel() != LATENT_DIM:
            raise ValueError("Invalid latent normalization dimensions.")

        if torch.any(scale <= 0):
            raise ValueError("All latent scales must be positive.")

        self.base_encoder = base_encoder

        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

    def forward(self, x):
        z = self.base_encoder(x)
        return (z - self.center) / self.scale


class NormalizedDecoder(nn.Module):
    """Invert latent normalization before decoding."""

    def __init__(self, base_decoder, center, scale):
        super().__init__()

        center = torch.as_tensor(center, dtype=torch.float32).flatten()
        scale = torch.as_tensor(scale, dtype=torch.float32).flatten()

        if center.numel() != LATENT_DIM or scale.numel() != LATENT_DIM:
            raise ValueError("Invalid latent normalization dimensions.")

        if torch.any(scale <= 0):
            raise ValueError("All latent scales must be positive.")

        self.base_decoder = base_decoder

        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

    def forward(self, z):
        z_original = z * self.scale + self.center
        return self.base_decoder(z_original)
