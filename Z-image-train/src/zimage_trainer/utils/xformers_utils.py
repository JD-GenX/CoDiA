import logging
from typing import Optional, Tuple, Dict, Any
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

XFORMERS_AVAILABLE = False
XFORMERS_VERSION = None

try:
    import xformers
    import xformers.ops as xops
    XFORMERS_AVAILABLE = True
    XFORMERS_VERSION = getattr(xformers, "__version__", "unknown")
    logger.info(f"✅ xformers {XFORMERS_VERSION} 已加载")
except ImportError:
    logger.info("⚠️ xformers 未安装，将使用 PyTorch 原生注意力")
except Exception as e:
    logger.warning(f"⚠️ xformers 加载失败: {e}")


@lru_cache(maxsize=1)
def check_xformers_availability() -> Dict[str, Any]:
    info = {
        "available": XFORMERS_AVAILABLE,
        "version": XFORMERS_VERSION,
        "memory_efficient_attention": False,
        "flash_attention": False,
        "cutlass": False,
        "triton": False,
        "cuda_available": torch.cuda.is_available(),
        "recommended_backend": "torch",
    }

    if not XFORMERS_AVAILABLE:
        return info

    try:
        info["memory_efficient_attention"] = hasattr(xops, "memory_efficient_attention")

        if hasattr(xops, "MemoryEfficientAttentionFlashAttentionOp"):
            info["flash_attention"] = True

        if hasattr(xops, "MemoryEfficientAttentionCutlassOp"):
            info["cutlass"] = True

        try:
            import triton
            info["triton"] = True
        except ImportError:
            pass

        if info["flash_attention"] and torch.cuda.is_available():
            cc = torch.cuda.get_device_capability()
            if cc[0] >= 8:
                info["recommended_backend"] = "xformers_flash"
            else:
                info["recommended_backend"] = "xformers"
        elif info["memory_efficient_attention"]:
            info["recommended_backend"] = "xformers"

    except Exception as e:
        logger.warning(f"xformers 功能检测失败: {e}")

    return info


def xformers_memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    p: float = 0.0,
) -> torch.Tensor:
    if not XFORMERS_AVAILABLE:
        return _pytorch_scaled_dot_product_attention(
            query, key, value, attn_bias, scale, p
        )

    try:
        if query.dim() == 4 and query.shape[1] != query.shape[2]:
            if query.shape[1] < query.shape[2]:
                query = query.transpose(1, 2)
                key = key.transpose(1, 2)
                value = value.transpose(1, 2)
                need_transpose_back = True
            else:
                need_transpose_back = False
        else:
            need_transpose_back = False

        output = xops.memory_efficient_attention(
            query, key, value,
            attn_bias=attn_bias,
            scale=scale,
            p=p if p > 0 else 0.0,
        )

        if need_transpose_back:
            output = output.transpose(1, 2)

        return output

    except Exception as e:
        logger.warning(f"xformers attention 失败，回退到 PyTorch: {e}")
        return _pytorch_scaled_dot_product_attention(
            query, key, value, attn_bias, scale, p
        )


def _pytorch_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    p: float = 0.0,
) -> torch.Tensor:
    if query.dim() == 4:
        if query.shape[2] > query.shape[1]:
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            need_transpose = True
        else:
            need_transpose = False
    else:
        need_transpose = False

    output = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attn_bias,
        dropout_p=p if p > 0 else 0.0,
        scale=scale,
    )

    if need_transpose:
        output = output.transpose(1, 2)

    return output


class XFormersAttention(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = True,
        enable_xformers: bool = True,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.enable_xformers = enable_xformers and XFORMERS_AVAILABLE

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        batch_size, seq_len, _ = query.shape

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim)

        if self.enable_xformers:
            attn_output = xformers_memory_efficient_attention(
                q, k, v,
                attn_bias=attn_mask,
                scale=self.scale,
                p=self.dropout if self.training else 0.0,
            )
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                scale=self.scale,
            )
            attn_output = attn_output.transpose(1, 2)

        attn_output = attn_output.contiguous().view(batch_size, seq_len, self.embed_dim)

        output = self.out_proj(attn_output)

        if not self.batch_first:
            output = output.transpose(0, 1)

        attn_weights = None
        if need_weights and not self.enable_xformers:
            logger.warning("xformers 模式下不支持返回注意力权重")

        return output, attn_weights


def enable_xformers_for_model(
    model: nn.Module,
    enable: bool = True,
    force: bool = False,
) -> bool:
    if not XFORMERS_AVAILABLE and enable:
        logger.warning("xformers 不可用，无法启用")
        return False

    if hasattr(model, "enable_xformers_memory_efficient_attention"):
        try:
            if enable:
                model.enable_xformers_memory_efficient_attention()
                logger.info(f"✅ 已为 {model.__class__.__name__} 启用 xformers")
            else:
                model.disable_xformers_memory_efficient_attention()
                logger.info(f"✅ 已为 {model.__class__.__name__} 禁用 xformers")
            return True
        except Exception as e:
            if force:
                logger.warning(f"强制启用 xformers 失败: {e}")
            else:
                logger.error(f"xformers 启用失败: {e}")
            return False

    enabled_count = 0
    for name, module in model.named_modules():
        if hasattr(module, "enable_xformers_memory_efficient_attention"):
            try:
                if enable:
                    module.enable_xformers_memory_efficient_attention()
                else:
                    module.disable_xformers_memory_efficient_attention()
                enabled_count += 1
            except Exception:
                pass

    if enabled_count > 0:
        logger.info(f"✅ 已为 {enabled_count} 个模块{'启用' if enable else '禁用'} xformers")
        return True

    logger.warning(f"模型 {model.__class__.__name__} 不支持 xformers")
    return False


def get_optimal_attention_backend(
    gpu_name: Optional[str] = None,
    memory_gb: Optional[float] = None,
    sequence_length: int = 4096,
) -> str:
    if gpu_name is None and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    if memory_gb is None and torch.cuda.is_available():
        memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    xf_info = check_xformers_availability()

    if not torch.cuda.is_available():
        return "torch"

    if sequence_length > 8192:
        if xf_info["available"]:
            return "xformers"
        return "sdpa"

    cc = torch.cuda.get_device_capability()

    if cc[0] >= 8:
        if xf_info["flash_attention"]:
            return "xformers"
        return "flash"

    if cc[0] >= 7:
        if xf_info["available"]:
            return "xformers"
        return "sdpa"

    return "torch"


def apply_xformers_to_transformer(
    transformer: nn.Module,
    enable: bool = True,
) -> None:
    if not XFORMERS_AVAILABLE and enable:
        logger.warning("xformers 不可用")
        return

    if enable_xformers_for_model(transformer, enable):
        return

    if enable:
        _replace_attention_with_xformers(transformer)
    else:
        logger.info("跳过 xformers 替换")


def _replace_attention_with_xformers(model: nn.Module) -> int:
    replaced = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            xf_attn = XFormersAttention(
                embed_dim=module.embed_dim,
                num_heads=module.num_heads,
                dropout=module.dropout,
                bias=module.in_proj_bias is not None,
                batch_first=module.batch_first,
                enable_xformers=True,
            )

            with torch.no_grad():
                if module.in_proj_weight is not None:
                    qkv_weight = module.in_proj_weight
                    d = module.embed_dim
                    xf_attn.q_proj.weight.copy_(qkv_weight[:d])
                    xf_attn.k_proj.weight.copy_(qkv_weight[d:2*d])
                    xf_attn.v_proj.weight.copy_(qkv_weight[2*d:])

                    if module.in_proj_bias is not None:
                        qkv_bias = module.in_proj_bias
                        xf_attn.q_proj.bias.copy_(qkv_bias[:d])
                        xf_attn.k_proj.bias.copy_(qkv_bias[d:2*d])
                        xf_attn.v_proj.bias.copy_(qkv_bias[2*d:])

                xf_attn.out_proj.weight.copy_(module.out_proj.weight)
                if module.out_proj.bias is not None:
                    xf_attn.out_proj.bias.copy_(module.out_proj.bias)

            parent_name = ".".join(name.split(".")[:-1])
            attr_name = name.split(".")[-1]

            if parent_name:
                parent = model
                for part in parent_name.split("."):
                    parent = getattr(parent, part)
                setattr(parent, attr_name, xf_attn)
            else:
                setattr(model, attr_name, xf_attn)

            replaced += 1
            logger.debug(f"替换注意力层: {name}")

    if replaced > 0:
        logger.info(f"✅ 替换了 {replaced} 个注意力层为 xformers 版本")

    return replaced


def benchmark_attention_backends(
    batch_size: int = 4,
    seq_len: int = 4096,
    num_heads: int = 16,
    head_dim: int = 64,
    num_runs: int = 100,
    warmup_runs: int = 10,
) -> Dict[str, float]:
    import time

    if not torch.cuda.is_available():
        logger.warning("CUDA 不可用，跳过基准测试")
        return {}

    device = torch.device("cuda")
    dtype = torch.float16

    q = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)

    results = {}

    def run_sdpa():
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        return F.scaled_dot_product_attention(q_t, k_t, v_t)

    for _ in range(warmup_runs):
        run_sdpa()
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(num_runs):
        run_sdpa()
    torch.cuda.synchronize()
    results["sdpa"] = (time.time() - start) / num_runs * 1000

    if XFORMERS_AVAILABLE:
        def run_xformers():
            return xops.memory_efficient_attention(q, k, v)

        for _ in range(warmup_runs):
            run_xformers()
        torch.cuda.synchronize()

        start = time.time()
        for _ in range(num_runs):
            run_xformers()
        torch.cuda.synchronize()
        results["xformers"] = (time.time() - start) / num_runs * 1000

    logger.info("=" * 50)
    logger.info(f"注意力后端基准测试 (B={batch_size}, N={seq_len}, H={num_heads}, D={head_dim})")
    logger.info("=" * 50)
    for backend, time_ms in sorted(results.items(), key=lambda x: x[1]):
        logger.info(f"  {backend}: {time_ms:.3f} ms")
    logger.info("=" * 50)

    return results


def is_xformers_available() -> bool:
    return XFORMERS_AVAILABLE


def get_xformers_version() -> Optional[str]:
    return XFORMERS_VERSION
