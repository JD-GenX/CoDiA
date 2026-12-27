import logging
import math
import re
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

ZIMAGE_TARGET_MODULES = [
    "Linear",
]

ZIMAGE_TARGET_NAMES = [
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "feed_forward",
]

ZIMAGE_ADALN_NAMES = [
    "adaLN",
]

EXCLUDE_PATTERNS = [
    r".*embedder.*",
    r".*pad_token.*",
    r".*norm.*",
    r".*adaLN.*",
    r".*refiner.*",
    r".*final_layer.*",
]


class LoRAModule(nn.Module):

    def __init__(
        self,
        lora_name: str,
        original_module: nn.Module,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha: float = 1.0,
        dropout: Optional[float] = None,
    ):
        super().__init__()

        self.lora_name = lora_name
        self.multiplier = multiplier
        self.lora_dim = lora_dim
        self.alpha = alpha

        if isinstance(original_module, nn.Linear):
            in_dim = original_module.in_features
            out_dim = original_module.out_features
        else:
            raise ValueError(f"Unsupported module type: {type(original_module)}")

        self.lora_down = nn.Linear(in_dim, lora_dim, bias=False)
        self.lora_up = nn.Linear(lora_dim, out_dim, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        object.__setattr__(self, '_original_forward', original_module.forward)

        self.scale = alpha / lora_dim

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        original_output = self._original_forward(x, *args, **kwargs)

        lora_output = self.lora_up(self.dropout(self.lora_down(x)))

        return original_output + lora_output * self.multiplier * self.scale

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [self.lora_down.weight, self.lora_up.weight]


class LoRANetwork(nn.Module):

    def __init__(
        self,
        unet: nn.Module,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha: float = 1.0,
        dropout: Optional[float] = None,
        target_names: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
    ):
        super().__init__()

        self.multiplier = multiplier
        self.lora_dim = lora_dim
        self.alpha = alpha
        self.dropout = dropout

        self.target_names = target_names or ZIMAGE_TARGET_NAMES
        self.exclude_patterns = exclude_patterns or EXCLUDE_PATTERNS

        self.lora_modules: Dict[str, LoRAModule] = {}
        self._create_modules(unet)

        self.unet_loras = nn.ModuleDict(self.lora_modules)

        logger.info(f"Created {len(self.lora_modules)} LoRA modules")

    def _should_target(self, name: str) -> bool:
        for pattern in self.exclude_patterns:
            if re.match(pattern, name):
                return False

        for target in self.target_names:
            if target in name:
                return True

        return False

    def _create_modules(self, model: nn.Module):
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and self._should_target(name):
                lora_name = name.replace(".", "_")

                lora_module = LoRAModule(
                    lora_name=lora_name,
                    original_module=module,
                    multiplier=self.multiplier,
                    lora_dim=self.lora_dim,
                    alpha=self.alpha,
                    dropout=self.dropout,
                )

                self.lora_modules[lora_name] = lora_module
                logger.debug(f"Created LoRA for: {name}")

    def apply_to(self, model: nn.Module):
        for name, module in model.named_modules():
            lora_name = name.replace(".", "_")
            if lora_name in self.lora_modules:
                lora_module = self.lora_modules[lora_name]
                module.forward = lora_module.forward

    def to(self, *args, **kwargs):
        self.unet_loras = self.unet_loras.to(*args, **kwargs)
        return self

    def prepare_optimizer_params(
        self,
        unet_lr: float = 1e-4,
        **kwargs,
    ) -> Tuple[List[Dict], List[str]]:
        params = []
        for lora_module in self.lora_modules.values():
            params.extend([
                {"params": lora_module.lora_down.weight, "lr": unet_lr},
                {"params": lora_module.lora_up.weight, "lr": unet_lr},
            ])

        descriptions = [f"LoRA (dim={self.lora_dim}, alpha={self.alpha})"]
        return params, descriptions

    def _convert_name_to_key(self, name: str) -> str:
        parts = name.split('_')
        result = []
        i = 0
        while i < len(parts):
            part = parts[i]
            if part.isdigit():
                result.append(part)
            elif part == 'to' and i+1 < len(parts) and parts[i+1] in ['q', 'k', 'v', 'out']:
                result.append(f'to_{parts[i+1]}')
                i += 1
            elif part == 'adaLN' and i+1 < len(parts) and parts[i+1] == 'modulation':
                result.append('adaLN_modulation')
                i += 1
            elif part == 'feed' and i+1 < len(parts) and parts[i+1] == 'forward':
                result.append('feed_forward')
                i += 1
            elif part == 'noise' and i+1 < len(parts) and parts[i+1] == 'refiner':
                result.append('noise_refiner')
                i += 1
            elif part == 'context' and i+1 < len(parts) and parts[i+1] == 'refiner':
                result.append('context_refiner')
                i += 1
            else:
                result.append(part)
            i += 1
        return '.'.join(result)

    def get_state_dict(
        self,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, torch.Tensor]:
        state_dict = {}

        for name, lora_module in self.lora_modules.items():
            base_key = self._convert_name_to_key(name)
            key = f"diffusion_model.{base_key}"

            state_dict[f"{key}.lora_down.weight"] = lora_module.lora_down.weight.to(dtype)
            state_dict[f"{key}.lora_up.weight"] = lora_module.lora_up.weight.to(dtype)
            state_dict[f"{key}.alpha"] = torch.tensor(float(self.alpha))

        return state_dict

    def save_weights(
        self,
        path: str,
        dtype: torch.dtype = torch.bfloat16,
        metadata: Optional[Dict[str, str]] = None,
    ):
        state_dict = self.get_state_dict(dtype)

        if metadata is None:
            metadata = {}
        metadata.update({
            "lora_dim": str(self.lora_dim),
            "alpha": str(self.alpha),
            "num_modules": str(len(self.lora_modules)),
        })

        save_file(state_dict, path, metadata=metadata)
        logger.info(f"Saved LoRA weights to {path}")

    def load_weights(self, path: str):
        from safetensors.torch import load_file

        state_dict = load_file(path)
        loaded = 0

        for name, lora_module in self.lora_modules.items():
            base_key = self._convert_name_to_key(name)

            formats = [
                f"diffusion_model.{base_key}",
                base_key,
                f"lora_unet_{name}",
            ]

            down_key = None
            up_key = None
            for prefix in formats:
                test_down = f"{prefix}.lora_down.weight"
                if test_down in state_dict:
                    down_key = test_down
                    up_key = f"{prefix}.lora_up.weight"
                    break

            if down_key and down_key in state_dict:
                lora_module.lora_down.weight.data.copy_(state_dict[down_key])
                loaded += 1
            if up_key and up_key in state_dict:
                lora_module.lora_up.weight.data.copy_(state_dict[up_key])

        logger.info(f"Loaded {loaded} LoRA modules from {path}")


def create_network(
    multiplier: float = 1.0,
    network_dim: int = 4,
    network_alpha: float = 1.0,
    vae: Optional[nn.Module] = None,
    text_encoders: Optional[List[nn.Module]] = None,
    unet: Optional[nn.Module] = None,
    neuron_dropout: Optional[float] = None,
    train_adaln: bool = False,
    **kwargs,
) -> LoRANetwork:
    if unet is None:
        raise ValueError("unet (Z-Image transformer) is required")

    target_names = list(ZIMAGE_TARGET_NAMES)
    exclude_patterns = list(EXCLUDE_PATTERNS)

    if train_adaln:
        target_names.extend(ZIMAGE_ADALN_NAMES)
        exclude_patterns = [p for p in exclude_patterns if "adaLN" not in p]
        logger.info("[LoRA] AdaLN 训练已启用")

    return LoRANetwork(
        unet=unet,
        multiplier=multiplier,
        lora_dim=network_dim,
        alpha=network_alpha,
        dropout=neuron_dropout,
        target_names=target_names,
        exclude_patterns=exclude_patterns,
        **kwargs,
    )
