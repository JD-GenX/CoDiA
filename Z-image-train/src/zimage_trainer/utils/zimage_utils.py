# Copyright 2025 Z-Image Team and musubi-tuner. All rights reserved.

import json
import logging
from typing import List, Optional, Union

import torch
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


VAE_SCALE_FACTOR = 8


def pack_latents(latents: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    batch_size, num_channels, height, width = latents.shape
    orig_size = (height, width)

    pad_h = height % 2
    pad_w = width % 2
    if pad_h or pad_w:
        latents = torch.nn.functional.pad(latents, (0, pad_w, 0, pad_h), mode='replicate')
        height = height + pad_h
        width = width + pad_w

    latents = latents.view(batch_size, num_channels, height // 2, 2, width // 2, 2)

    latents = latents.permute(0, 2, 4, 1, 3, 5)

    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels * 4)

    return latents, orig_size


def unpack_latents(
    latents: torch.Tensor,
    orig_height: int,
    orig_width: int,
) -> torch.Tensor:
    batch_size, num_patches, channels = latents.shape

    pad_h = orig_height % 2
    pad_w = orig_width % 2
    padded_height = orig_height + pad_h
    padded_width = orig_width + pad_w

    expected_patches = (padded_height // 2) * (padded_width // 2)
    if num_patches != expected_patches:
        raise ValueError(
            f"Dimension mismatch: packed latents have {num_patches} patches, "
            f"but orig_height={orig_height}, orig_width={orig_width} (padded to {padded_height}x{padded_width}) "
            f"implies {expected_patches} patches"
        )

    latents = latents.view(batch_size, padded_height // 2, padded_width // 2, channels // 4, 2, 2)

    latents = latents.permute(0, 3, 1, 4, 2, 5)

    latents = latents.reshape(batch_size, channels // 4, padded_height, padded_width)

    if pad_h or pad_w:
        latents = latents[:, :, :orig_height, :orig_width]

    return latents


def _convert_zimage_vae_keys(state_dict: dict) -> dict:
    import re

    new_state_dict = {}

    for key, value in state_dict.items():
        new_key = key

        new_key = re.sub(r'encoder\.down\.(\d+)\.block\.(\d+)', r'encoder.down_blocks.\1.resnets.\2', new_key)

        new_key = re.sub(r'decoder\.up\.(\d+)\.block\.(\d+)', r'decoder.up_blocks.\1.resnets.\2', new_key)

        new_key = re.sub(r'encoder\.down\.(\d+)\.downsample', r'encoder.down_blocks.\1.downsamplers.0', new_key)

        new_key = re.sub(r'decoder\.up\.(\d+)\.upsample', r'decoder.up_blocks.\1.upsamplers.0', new_key)

        new_key = re.sub(r'encoder\.mid\.block_1', r'encoder.mid_block.resnets.0', new_key)
        new_key = re.sub(r'encoder\.mid\.block_2', r'encoder.mid_block.resnets.1', new_key)

        new_key = re.sub(r'decoder\.mid\.block_1', r'decoder.mid_block.resnets.0', new_key)
        new_key = re.sub(r'decoder\.mid\.block_2', r'decoder.mid_block.resnets.1', new_key)

        new_key = re.sub(r'encoder\.mid\.attn_1', r'encoder.mid_block.attentions.0', new_key)

        new_key = re.sub(r'decoder\.mid\.attn_1', r'decoder.mid_block.attentions.0', new_key)

        new_key = re.sub(r'\.k\.', r'.to_k.', new_key)
        new_key = re.sub(r'\.q\.', r'.to_q.', new_key)
        new_key = re.sub(r'\.v\.', r'.to_v.', new_key)
        new_key = re.sub(r'\.proj_out\.', r'.to_out.0.', new_key)
        new_key = re.sub(r'\.norm\.', r'.group_norm.', new_key)

        new_key = re.sub(r'\.nin_shortcut\.', r'.conv_shortcut.', new_key)
        new_key = re.sub(r'\.norm1\.', r'.norm1.', new_key)
        new_key = re.sub(r'\.norm2\.', r'.norm2.', new_key)

        new_key = re.sub(r'encoder\.norm_out', r'encoder.conv_norm_out', new_key)

        new_key = re.sub(r'decoder\.norm_out', r'decoder.conv_norm_out', new_key)

        new_state_dict[new_key] = value

    return new_state_dict


def load_vae(
    vae_path: str,
    device: Union[str, torch.device] = "cpu",
    disable_mmap: bool = False,
    dtype: torch.dtype = torch.float32,
):
    import os
    try:
        from diffusers import AutoencoderKL
    except ImportError:
        raise ImportError("diffusers is required for loading VAE")

    logger.info(f"Loading VAE from {vae_path}")

    if vae_path.endswith(".safetensors"):
        vae = AutoencoderKL.from_single_file(
            vae_path,
            torch_dtype=dtype,
            local_files_only=True,
        )
    else:
        vae = AutoencoderKL.from_pretrained(
            vae_path,
            torch_dtype=dtype,
            local_files_only=True,
        )

    vae = vae.to(device)
    vae.eval()

    logger.info(f"VAE loaded successfully on {device}")
    return vae


def load_transformer(
    transformer_path: str,
    device: Union[str, torch.device] = "cpu",
    torch_dtype: Optional[torch.dtype] = None,
    attn_mode: str = "torch",
    split_attn: bool = False,
    num_layers: Optional[int] = None,
    model_size: str = "turbo",
    fp8_scaled: bool = False,
    lora_weights_list: Optional[dict] = None,
    lora_multipliers: Optional[list] = None,
    disable_numpy_memmap: bool = False,
):
    try:
        from zimage_trainer.models.transformer_z_image import ZImageTransformer2DModel
        logger.info("  [LOCAL] 使用本地修复版 ZImageTransformer2DModel (use_reentrant=False)")
    except ImportError as e:
        logger.error(f"Failed to load local Z-Image model: {e}")
        from diffusers import ZImageTransformer2DModel
        logger.warning("  [FALLBACK] 使用 diffusers 版本 ZImageTransformer2DModel")

    logger.info(f"Loading Z-Image transformer from {transformer_path}")

    if torch_dtype is None:
        torch_dtype = torch.bfloat16

    if transformer_path.endswith(".safetensors"):
        transformer = ZImageTransformer2DModel.from_single_file(
            transformer_path,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )
    else:
        transformer = ZImageTransformer2DModel.from_pretrained(
            transformer_path,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )

    transformer = transformer.to(device)
    transformer.eval()

    logger.info(f"Z-Image transformer loaded successfully on {device}")
    return transformer


def load_pipeline(
        transformer_path: str,
        device: Union[str, torch.device] = "cpu",
        torch_dtype: Optional[torch.dtype] = None,
        attn_mode: str = "torch",
        split_attn: bool = False,
        num_layers: Optional[int] = None,
        model_size: str = "turbo",
        fp8_scaled: bool = False,
        lora_weights_list: Optional[dict] = None,
        lora_multipliers: Optional[list] = None,
        disable_numpy_memmap: bool = False,
):

    if torch_dtype is None:
        torch_dtype = torch.bfloat16
    from diffusers import ZImageImg2ImgPipeline
    if transformer_path.endswith(".safetensors"):
        pipe = ZImageImg2ImgPipeline.from_single_file(
            transformer_path,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )
    else:
        pipe = ZImageImg2ImgPipeline.from_pretrained(
            transformer_path,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )

    pipe = pipe.to(device)
    pipe.transformer.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()


    logger.info(f"Z-Image pipeline loaded successfully on {device}")
    return pipe


def load_text_encoder_and_tokenizer(model_path: str, device: Union[str, torch.device] = "cpu"):
    try:
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        raise ImportError("transformers is required. Install it with: pip install transformers")

    logger.info(f"Loading text encoder from {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    text_encoder = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)

    text_encoder.eval()

    logger.info("Text encoder and tokenizer loaded successfully")
    return text_encoder, tokenizer


class FlowMatchEulerScheduler:

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 3.0,
        use_dynamic_shifting: bool = True,
        base_shift: float = 0.5,
        max_shift: float = 1.15,
        base_image_seq_len: int = 256,
        max_image_seq_len: int = 4096,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.use_dynamic_shifting = use_dynamic_shifting
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.base_image_seq_len = base_image_seq_len
        self.max_image_seq_len = max_image_seq_len

        self.timesteps = None
        self.sigmas = None
        self._step_index = None

        self.config = type('Config', (), {
            'shift': shift,
            'use_dynamic_shifting': use_dynamic_shifting,
            'base_shift': base_shift,
            'max_shift': max_shift,
            'base_image_seq_len': base_image_seq_len,
            'max_image_seq_len': max_image_seq_len,
        })()

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Union[str, torch.device] = "cpu",
        sigmas: Optional[List[float]] = None,
        mu: Optional[float] = None,
    ):
        if sigmas is not None:
            self.sigmas = torch.tensor(sigmas, dtype=torch.float32, device=device)
        else:
            self.sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)

        if mu is not None:
            self.sigmas = self._apply_shift(self.sigmas, mu)

        self.timesteps = self.sigmas[:-1] * self.num_train_timesteps
        self._step_index = 0

    def _apply_shift(self, sigmas: torch.Tensor, mu: float) -> torch.Tensor:
        return mu * sigmas / (1 + (mu - 1) * sigmas)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        return_dict: bool = False,
    ):
        if self._step_index is None:
            self._step_index = 0

        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]

        dt = sigma_next - sigma
        prev_sample = sample + dt * model_output

        self._step_index += 1

        if return_dict:
            return {"prev_sample": prev_sample}
        return (prev_sample,)

    def scale_noise(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(timestep, torch.Tensor):
            t = timestep.view(-1, 1, 1, 1).to(sample.device, sample.dtype)
        else:
            t = torch.tensor([timestep], device=sample.device, dtype=sample.dtype).view(-1, 1, 1, 1)

        if t.max() > 1:
            t = t / self.num_train_timesteps

        return (1 - t) * sample + t * noise


def load_scheduler(scheduler_type: str = "flow_match_euler", use_diffusers: bool = False):
    if scheduler_type == "flow_match_euler":
        if use_diffusers:
            try:
                from diffusers import FlowMatchEulerDiscreteScheduler
            except ImportError:
                raise ImportError("diffusers is required for use_diffusers=True")
            scheduler = FlowMatchEulerDiscreteScheduler()
        else:
            scheduler = FlowMatchEulerScheduler()
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    logger.info(f"Loaded scheduler: {scheduler_type} (local={not use_diffusers})")
    return scheduler


def decode_latents_to_pixels(vae, latents: torch.Tensor, is_scaled_latents: bool = True) -> torch.Tensor:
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


def create_pipeline_from_components(
    vae,
    text_encoder,
    tokenizer,
    transformer,
    scheduler,
):
    try:
        from diffusers import ZImagePipeline
    except ImportError:
        raise ImportError("diffusers>=0.32.0 is required for ZImagePipeline")

    pipeline = ZImagePipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    )

    logger.info("Created Z-Image pipeline from components")
    return pipeline
