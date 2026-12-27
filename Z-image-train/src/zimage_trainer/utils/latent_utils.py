from typing import Tuple

import torch


def pack_latents(
    latents: torch.Tensor,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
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
