import logging
from typing import Optional, Union

import torch

logger = logging.getLogger(__name__)

VAE_SCALE_FACTOR = 8
SCALING_FACTOR = 0.3611
SHIFT_FACTOR = 0.1159


def load_vae(
    vae_path: str,
    device: Union[str, torch.device] = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    from diffusers import AutoencoderKL
    import os

    logger.info(f"Loading VAE from {vae_path}")

    if os.path.isdir(vae_path):
        vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=dtype)
    elif vae_path.endswith(".safetensors"):
        vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=dtype)
    else:
        raise ValueError(f"Unsupported VAE path format: {vae_path}")

    vae.to(device)
    vae.eval()
    vae.requires_grad_(False)

    logger.info(f"VAE loaded: scaling={getattr(vae.config, 'scaling_factor', 'N/A')}, "
                f"shift={getattr(vae.config, 'shift_factor', 'N/A')}")
    return vae


def decode_latents_to_pixels(
    vae,
    latents: torch.Tensor,
    is_scaled_latents: bool = True,
) -> torch.Tensor:
    if latents.dim() == 5:
        if latents.shape[1] == 1:
            latents = latents.squeeze(1)
        elif latents.shape[2] == 1:
            latents = latents.squeeze(2)
        else:
            latents = latents[:, :, 0, :, :]

    latents = latents.to(vae.dtype)

    if is_scaled_latents:
        if hasattr(vae.config, 'scaling_factor'):
            latents = latents / vae.config.scaling_factor
        if hasattr(vae.config, 'shift_factor'):
            latents = latents + vae.config.shift_factor

    with torch.no_grad():
        pixels = vae.decode(latents, return_dict=False)[0]

    pixels = (pixels / 2 + 0.5).clamp(0, 1)

    return pixels


def encode_pixels_to_latents(
    vae,
    pixels: torch.Tensor,
    use_scaled: bool = True,
) -> torch.Tensor:
    pixels = pixels * 2.0 - 1.0
    pixels = pixels.to(vae.device, dtype=vae.dtype)

    with torch.no_grad():
        latent = vae.encode(pixels).latent_dist.sample()

    if use_scaled:
        scaling_factor = getattr(vae.config, 'scaling_factor', SCALING_FACTOR)
        shift_factor = getattr(vae.config, 'shift_factor', SHIFT_FACTOR)
        latent = (latent - shift_factor) * scaling_factor

    return latent


def convert_latents_prototype_to_pipeline(
    latents: torch.Tensor,
    scaling_factor: float = SCALING_FACTOR,
    shift_factor: float = SHIFT_FACTOR,
) -> torch.Tensor:
    return (latents - shift_factor) * scaling_factor


def convert_latents_pipeline_to_prototype(
    latents: torch.Tensor,
    scaling_factor: float = SCALING_FACTOR,
    shift_factor: float = SHIFT_FACTOR,
) -> torch.Tensor:
    return latents / scaling_factor + shift_factor
