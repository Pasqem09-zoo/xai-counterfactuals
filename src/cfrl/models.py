
"""VAE models and latent-space normalization for CFRL.

This module loads the pretrained Stable Diffusion VAE and defines
the encoder and decoder used by CFRL.

Classes:
- VAEEncoder: encode images into flattened latent representations.
- VAEDecoder: reconstruct images from latent representations.
- NormalizedEncoder: encode images and standardize their latent values.
- NormalizedDecoder: reverse latent normalization before decoding.

Functions:
- load_vae: load and freeze the pretrained VAE.
"""

import torch
import torch.nn as nn

from diffusers import AutoencoderKL

from src.config import DEVICE, VAE_LATENT_SHAPE, VAE_LATENT_DIM


def load_vae(model_name, device=DEVICE):
    """Load the pretrained Stable Diffusion VAE and freeze its parameters.

    The VAE is kept in evaluation mode and moved to the selected device.
    Its weights are not updated during CFRL training.
    """

    vae = AutoencoderKL.from_pretrained(model_name)
    vae = vae.to(device).eval()
    vae.requires_grad_(False)

    return vae


class VAEEncoder(nn.Module):
    """Encode RGB images into flattened latent representations.

    The encoder uses the mode of the VAE latent distribution and
    returns a vector of dimension VAE_LATENT_DIM for each image.
    """

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        """Encode images and flatten the resulting latent tensors."""

        z = self.vae.encode(x).latent_dist.mode()
        return z.flatten(start_dim=1)


class VAEDecoder(nn.Module):
    """Reconstruct RGB images from flattened latent representations."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z):
        """Reshape latent vectors and decode them into images."""

        z = z.reshape(-1, *VAE_LATENT_SHAPE)
        return self.vae.decode(z).sample


class NormalizedEncoder(nn.Module):
    """Encode images and standardize their latent representations.

    The normalization parameters are estimated during dataset
    preparation and reused during CFRL training.
    """

    def __init__(self, base_encoder, center, scale):
        super().__init__()

        center = torch.as_tensor(center, dtype=torch.float32).flatten()
        scale = torch.as_tensor(scale, dtype=torch.float32).flatten()

        if center.numel() != VAE_LATENT_DIM or scale.numel() != VAE_LATENT_DIM:
            raise ValueError("Invalid latent normalization dimensions.")

        if not torch.isfinite(center).all() or not torch.isfinite(scale).all():
            raise ValueError("Normalization parameters must be finite.")

        if torch.any(scale <= 0):
            raise ValueError("Latent scales must be positive.")

        self.base_encoder = base_encoder

        # Register normalization parameters as model buffers.
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

    def forward(self, x):
        """Encode images and apply latent normalization."""

        z = self.base_encoder(x)
        return (z - self.center) / self.scale


class NormalizedDecoder(nn.Module):
    """Reverse latent normalization before reconstructing images.

    It applies the inverse transformation using the same center
    and scale used by the NormalizedEncoder.
    """

    def __init__(self, base_decoder, center, scale):
        super().__init__()

        center = torch.as_tensor(center, dtype=torch.float32).flatten()
        scale = torch.as_tensor(scale, dtype=torch.float32).flatten()

        if center.numel() != VAE_LATENT_DIM or scale.numel() != VAE_LATENT_DIM:
            raise ValueError("Invalid latent normalization dimensions.")

        if not torch.isfinite(center).all() or not torch.isfinite(scale).all():
            raise ValueError("Normalization parameters must be finite.")

        if torch.any(scale <= 0):
            raise ValueError("Latent scales must be positive.")

        self.base_decoder = base_decoder

        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

    def forward(self, z):
        """Reverse normalization and reconstruct the original images."""

        z_original = z * self.scale + self.center

        # Gradients must flow through the decoder to update the Actor.
        return self.base_decoder(z_original)