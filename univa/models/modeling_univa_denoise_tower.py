from univa.models.configuration_univa_denoise_tower import UnivaDenoiseTowerConfig
from transformers.modeling_utils import PreTrainedModel

from typing import Any, Dict, Optional, Tuple, Union
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from diffusers import FluxTransformer2DModel, SD3Transformer2DModel
from diffusers.utils import is_torch_version
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from torch.nn.utils.rnn import pad_sequence

try:
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
except ImportError as e:
    raise ImportError(
        "无法导入 ZImageTransformer2DModel。\n"
        "请先运行安装脚本: bash scripts/setup_zimage.sh\n"
        f"原始错误: {e}"
    )

import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
ZIMAGE_TRAIN_PATH = os.path.join(PROJECT_ROOT, 'Z-image-train')
sys.path.insert(0, ZIMAGE_TRAIN_PATH)
from src.zimage_trainer.acrf_trainer import ACRFTrainer


class ResidualDenoiseProjector(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, hidden_mult: int = 3):
        super().__init__()
        hidden_dim = out_dim * hidden_mult
        self.skip = nn.Linear(in_dim, out_dim)
        self.main = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.main(x)


def _find_subsequence(sequence: torch.Tensor, pattern: torch.Tensor) -> int:
    seq_len = sequence.shape[0]
    pat_len = pattern.shape[0]
    if pat_len == 0 or seq_len < pat_len:
        return -1
    for i in range(seq_len - pat_len + 1):
        if torch.all(sequence[i:i + pat_len] == pattern):
            return i
    return -1


def _decode_ids_to_char_offsets(ids_list, tokenizer):
    decoded = ""
    char_offsets = []
    for tid in ids_list:
        char_offsets.append(len(decoded))
        decoded += tokenizer.decode([tid], skip_special_tokens=False)
    char_offsets.append(len(decoded))
    return decoded, char_offsets


def _find_char_pos_for_marker(decoded, marker="标题文字为", last=False):
    prefixes = ["，" + marker, "," + marker, marker]
    if last:
        best = -1
        for prefix in prefixes:
            p = decoded.rfind(prefix)
            if p > best:
                best = p
        return best
    else:
        for prefix in prefixes:
            p = decoded.find(prefix)
            if p >= 0:
                return p
        return -1


def _char_pos_to_tok_idx(char_offsets, char_pos, n_tokens, trim_straddling=True):
    tok_idx = n_tokens
    for i in range(n_tokens):
        if char_offsets[i] >= char_pos:
            tok_idx = i
            break
    if trim_straddling and tok_idx > 1 and char_offsets[tok_idx - 1] < char_pos < char_offsets[tok_idx]:
        tok_idx -= 1
    return tok_idx


def _find_title_text_boundary_by_decode(
    ids_tensor: torch.Tensor, tokenizer, marker: str = "标题文字为"
):
    ids_list = ids_tensor.tolist()
    decoded, char_offsets = _decode_ids_to_char_offsets(ids_list, tokenizer)

    cut_pos = _find_char_pos_for_marker(decoded, marker)
    if cut_pos < 0:
        return -1

    tok_idx = _char_pos_to_tok_idx(char_offsets, cut_pos, len(ids_list), trim_straddling=True)
    return tok_idx if tok_idx > 0 else -1


def _strip_title_text_from_sequence(
    ids_tensor: torch.Tensor, emb_tensor: torch.Tensor, tokenizer, marker: str = "标题文字为"
):
    ids_list = ids_tensor.tolist()
    decoded, char_offsets = _decode_ids_to_char_offsets(ids_list, tokenizer)
    n = len(ids_list)

    cut_start_char = _find_char_pos_for_marker(decoded, marker, last=True)
    if cut_start_char < 0:
        return emb_tensor, -1, -1

    period_pos = decoded.find("。", cut_start_char + len(marker))
    if period_pos < 0:
        return emb_tensor, -1, -1
    cut_end_char = period_pos + 1

    tok_start = _char_pos_to_tok_idx(char_offsets, cut_start_char, n, trim_straddling=False)
    tok_end = _char_pos_to_tok_idx(char_offsets, cut_end_char, n, trim_straddling=False)

    if tok_end > tok_start and tok_end <= n:
        if char_offsets[tok_end - 1] < cut_end_char < char_offsets[tok_end]:
            tok_end -= 1

    if tok_start >= tok_end or tok_start <= 0:
        return emb_tensor, -1, -1

    return torch.cat([emb_tensor[:tok_start], emb_tensor[tok_end:]], dim=0), tok_start, tok_end


def _find_tag_boundaries_by_decode(
    ids_tensor: torch.Tensor, tokenizer, tag_open: str = "<prompt>", tag_close: str = "</prompt>"
):
    ids_list = ids_tensor.tolist()
    decoded = ""
    char_offsets = []
    for tid in ids_list:
        char_offsets.append(len(decoded))
        decoded += tokenizer.decode([tid], skip_special_tokens=False)
    char_offsets.append(len(decoded))

    open_pos = decoded.rfind(tag_open)
    close_pos = decoded.rfind(tag_close)
    if open_pos < 0 or close_pos < 0 or close_pos <= open_pos:
        return -1, -1, ""

    content_char_start = open_pos + len(tag_open)
    content_char_end = close_pos
    content_text = decoded[content_char_start:content_char_end]

    tok_start = -1
    for i in range(len(ids_list)):
        if char_offsets[i] >= content_char_start:
            tok_start = i
            break

    tok_end = len(ids_list)
    for i in range(len(ids_list)):
        if char_offsets[i] >= content_char_end:
            tok_end = i
            break

    n_tokens = tok_end - tok_start

    trim_end = False
    if tok_end > 0 and n_tokens > 1:
        if char_offsets[tok_end] > content_char_end:
            trim_end = True

    trim_start = False
    if tok_start >= 0 and (n_tokens - (1 if trim_end else 0)) > 1:
        if char_offsets[tok_start] < content_char_start:
            trim_start = True

    if trim_end:
        tok_end -= 1
    if trim_start:
        tok_start += 1

    if tok_start < 0 or tok_end <= tok_start:
        return -1, -1, content_text
    return tok_start, tok_end, content_text


class UnivaDenoiseTower(PreTrainedModel):
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_flash_attn_2 = True
    config_class = UnivaDenoiseTowerConfig

    def __init__(self, config: UnivaDenoiseTowerConfig):
        super().__init__(config)
        self.config = config
        if config.denoiser_type == "flux":
            from AutoPP.src.train.model import OminiModel

            denoiser_cfg = config.denoiser_config if isinstance(config.denoiser_config, dict) else {}

            print(denoiser_cfg)
            flux_pipe_id = denoiser_cfg.get("flux_path", None)
            lora_config = denoiser_cfg.get("lora_config", None)

            omini_model = OminiModel(
                flux_pipe_id=flux_pipe_id,
                lora_config=lora_config,
                model_config=denoiser_cfg.get("model_config", {}),
                optimizer_config=denoiser_cfg.get("optimizer_config", None),
                gradient_checkpointing=denoiser_cfg.get("gradient_checkpointing", True),
                char_model=denoiser_cfg.get("char_model", False)
            )
            self.denoiser = omini_model

        elif config.denoiser_type == "zimage":
            denoiser_cfg = config.denoiser_config if isinstance(config.denoiser_config, dict) else {}
            print(f"[UnivaDenoiseTower] Loading Z-Image: {denoiser_cfg}")

            import os
            zimage_path = os.environ.get("ZIMAGE_DIR") or denoiser_cfg.get("zimage_path")
            if not zimage_path:
                raise ValueError(
                    "未能确定 Z-Image 模型路径。请二选一：\n"
                    "  1) 设置环境变量 ZIMAGE_DIR=/path/to/z_image_merged_lora\n"
                    "  2) 在模型 config.json 的 "
                    "denoise_tower.denoiser_config.zimage_path 中写入该路径"
                )
            transformer_path = os.path.join(zimage_path, "transformer")

            if not os.path.exists(transformer_path):
                raise ValueError(
                    f"Z-Image transformer not found at: {transformer_path}\n"
                    f"Expected directory structure: {zimage_path}/transformer/\n"
                    f"Available subdirs: {os.listdir(zimage_path) if os.path.exists(zimage_path) else 'N/A'}"
                )

            print(f"[UnivaDenoiseTower] Loading Z-Image Transformer from: {transformer_path}")
            self.denoiser = ZImageTransformer2DModel.from_pretrained(
                transformer_path,
                torch_dtype=torch.bfloat16
            )

            self.acrf_trainer = ACRFTrainer(
                num_train_timesteps=1000,
                turbo_steps=denoiser_cfg.get("turbo_steps", 10),
                shift=3.0,
            )

            if denoiser_cfg.get("gradient_checkpointing", True):
                self.denoiser.gradient_checkpointing = True
                if hasattr(self.denoiser, 'enable_gradient_checkpointing'):
                    self.denoiser.enable_gradient_checkpointing()
                print(f"[UnivaDenoiseTower] ✅ Gradient checkpointing enabled: {self.denoiser.gradient_checkpointing}")
            else:
                print(f"[UnivaDenoiseTower] ⚠️  Gradient checkpointing disabled")

            print(f"[UnivaDenoiseTower] Z-Image loaded, turbo_steps={denoiser_cfg.get('turbo_steps', 10)}")

            ROPE_AXIS0_MIN = 4096
            if hasattr(self.denoiser, "rope_embedder") and self.denoiser.rope_embedder is not None:
                old_rope = self.denoiser.rope_embedder
                if old_rope.axes_lens[0] < ROPE_AXIS0_MIN:
                    new_axes_lens = list(old_rope.axes_lens)
                    new_axes_lens[0] = ROPE_AXIS0_MIN
                    new_rope = type(old_rope)(
                        theta=old_rope.theta,
                        axes_dims=old_rope.axes_dims,
                        axes_lens=new_axes_lens,
                    )
                    self.denoiser.rope_embedder = new_rope
                    print(f"[UnivaDenoiseTower] Extended rope_embedder axes_lens[0]: {old_rope.axes_lens[0]} -> {ROPE_AXIS0_MIN}")
                else:
                    print(f"[UnivaDenoiseTower] rope_embedder axes_lens[0]={old_rope.axes_lens[0]} already >= {ROPE_AXIS0_MIN}, no patch needed")

        elif config.denoiser_type == "sd3":
            self.denoiser = SD3Transformer2DModel.from_config(config.denoiser_config)
        else:
            raise ValueError(f"Unknown denoiser type: {config.denoiser_type}")

        self._init_denoise_projector()
        self._init_vae_projector()
        self._init_siglip_projector()

    def _init_denoise_projector(self):
        if self.config.denoise_projector_type == "mlp2x_gelu":
            self.denoise_projector = nn.Sequential(
                nn.Linear(
                    self.config.input_hidden_size,
                    self.config.output_hidden_size * 3,
                ),
                nn.SiLU(),
                nn.Linear(
                    self.config.output_hidden_size * 3, self.config.output_hidden_size
                ),
            )
        elif self.config.denoise_projector_type == "mlp_deep_residual":
            self.denoise_projector = ResidualDenoiseProjector(
                in_dim=self.config.input_hidden_size,
                out_dim=self.config.output_hidden_size,
                hidden_mult=3,
            )
            print(
                f"[UnivaDenoiseTower] denoise_projector: ResidualDenoiseProjector "
                f"({self.config.input_hidden_size} → {self.config.output_hidden_size}), "
                f"hidden={self.config.output_hidden_size * 3}, 4-layer + skip"
            )
        else:
            raise ValueError(
                f"Unknown denoise_projector_type: {self.config.denoise_projector_type}"
            )

    def _init_vae_projector(self):
        if self.config.vae_projector_type == "mlp2x_gelu":
            self.vae_projector = nn.Sequential(
                nn.Linear(
                    self.config.vae_input_hidden_size,
                    3072,
                ),
                nn.SiLU(),
                nn.Linear(
                    3072,
                    self.config.output_hidden_size,
                ),
            )
        else:
            raise ValueError(
                f"Unknown vae_projector_type: {self.config.vae_projector_type}"
            )

    def _init_siglip_projector(self):
        self.siglip_projector = nn.Sequential(
            nn.Linear(
                1152,
                4096 * 3,
            ),
            nn.SiLU(),
            nn.Linear(
                4096 * 3,
                4096,
            ),
        )

    def _init_convnext_projector(self):
        self.convnext_projector = nn.Sequential(
            nn.Linear(
                1152,
                4096 * 3,
            ),
            nn.SiLU(),
            nn.Linear(
                4096 * 3,
                4096,
            ),
        )

    @staticmethod
    def _insert_image_feats(
        encoder_h, img_feats, img_pos, output_hidden_size, vae_projector
    ):
        B, L, D = encoder_h.shape
        device = encoder_h.device

        flat_feats = []
        flat_pos = []
        for feats_list, pos_list in zip(img_feats, img_pos):
            assert len(feats_list) == len(pos_list)
            if len(feats_list) == 0:
                concat_f = torch.empty(0, output_hidden_size, device=device)
                pos_expanded = torch.empty(0, dtype=torch.long, device=device)
            else:
                concat_f = torch.cat(feats_list, dim=0)
                concat_f = vae_projector(concat_f)
                pos_expanded = torch.cat(
                    [
                        torch.full(
                            (f.shape[0],), p - 1, dtype=torch.long, device=device
                        )
                        for f, p in zip(feats_list, pos_list)
                    ],
                    dim=0,
                )
            flat_feats.append(concat_f)
            flat_pos.append(pos_expanded)

        padded_feats = pad_sequence(flat_feats, batch_first=True)
        pos_pad = pad_sequence(flat_pos, batch_first=True, padding_value=L)

        orig_key = (
            (torch.arange(L, device=device) * 2).unsqueeze(0).expand(B, -1)
        )
        ins_key = pos_pad * 2 + 1

        all_keys = torch.cat([orig_key, ins_key], dim=1)
        all_feats = torch.cat([encoder_h, padded_feats], dim=1)
        sort_idx = all_keys.argsort(dim=1)
        new_seq = all_feats.gather(
            1, sort_idx.unsqueeze(-1).expand(-1, -1, D)
        )

        return new_seq

    @staticmethod
    def _compute_snr_weights(timesteps, num_train_timesteps=1000, snr_gamma=5.0, snr_floor=0.1):
        sigmas = timesteps.float() / num_train_timesteps
        sigmas = sigmas.clamp(min=0.001, max=0.999)
        snr = ((1 - sigmas) / sigmas) ** 2
        clipped_snr = torch.clamp(snr, max=snr_gamma)
        snr_weight = clipped_snr / (snr + 1)
        if snr_floor > 0:
            snr_weight = torch.maximum(snr_weight, torch.tensor(snr_floor, device=snr_weight.device))
        return snr_weight

    @staticmethod
    def _trim_by_attention_mask(encoder_hidden_states, enc_attention_mask):
        if enc_attention_mask is None:
            return [encoder_hidden_states[i] for i in range(encoder_hidden_states.shape[0])]
        caps = []
        for b_idx in range(encoder_hidden_states.shape[0]):
            mask = enc_attention_mask[b_idx].bool().to(encoder_hidden_states.device)
            valid = encoder_hidden_states[b_idx][mask] if torch.any(mask) else encoder_hidden_states[b_idx]
            caps.append(valid)
        return caps

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.config.denoiser_type == "zimage":
            pixel_values = kwargs.pop("pixel_values")
            condition_latents_batch = kwargs.pop("condition_latents")
            accelerator = kwargs.pop("accelerator")
            vae = kwargs.pop("vae")
            _ = kwargs.pop("text_mask", None)
            _ = kwargs.pop("bboxes", None)
            _ = kwargs.pop("condition_types", None)
            enc_attention_mask = kwargs.pop("enc_attention_mask", None)
            _ = kwargs.pop("char_latent", None)
            _ = kwargs.pop("char_pos", None)
            _ = kwargs.pop("descriptions", None)
            input_ids_for_text_filter = kwargs.pop("input_ids_for_text_filter", None)
            image_token_id_for_filter = kwargs.pop("image_token_id_for_filter", None)
            te_text_embeds = kwargs.pop("te_text_embeds", None)
            strip_title_from_mlp = kwargs.pop("strip_title_from_mlp", False)
            strip_title_tokenizer = kwargs.pop("strip_title_tokenizer", None)

            prefix_prompt_embeds = kwargs.pop("prefix_prompt_embeds", None)
            if prefix_prompt_embeds is not None:
                encoder_hidden_states = torch.concat(
                    [encoder_hidden_states, prefix_prompt_embeds], dim=1
                )

            _ = kwargs.pop("prompt_start_token_ids", None)
            _ = kwargs.pop("prompt_end_token_ids", None)
            filter_prompt_tokenizer = kwargs.pop("filter_prompt_tokenizer", None)

            if (
                input_ids_for_text_filter is not None
                and image_token_id_for_filter is not None
                and encoder_hidden_states is not None
                and input_ids_for_text_filter.ndim == 2
                and encoder_hidden_states.ndim == 3
                and input_ids_for_text_filter.shape[0] == encoder_hidden_states.shape[0]
                and input_ids_for_text_filter.shape[1] == encoder_hidden_states.shape[1]
            ):
                ids_for_filter = input_ids_for_text_filter.to(encoder_hidden_states.device)
                attn_for_filter = (
                    enc_attention_mask.to(encoder_hidden_states.device)
                    if enc_attention_mask is not None and enc_attention_mask.shape == input_ids_for_text_filter.shape
                    else None
                )
                caps = []
                for b_idx in range(encoder_hidden_states.shape[0]):
                    if filter_prompt_tokenizer is not None:
                        _ids = ids_for_filter[b_idx]
                        if attn_for_filter is not None:
                            _valid = attn_for_filter[b_idx].bool()
                            _ids_valid = _ids[_valid]
                            _emb_valid = encoder_hidden_states[b_idx][_valid]
                        else:
                            _ids_valid = _ids
                            _emb_valid = encoder_hidden_states[b_idx]

                        _ps, _pe, _ctxt = _find_tag_boundaries_by_decode(
                            _ids_valid, filter_prompt_tokenizer
                        )
                        if _ps >= 0 and _pe > _ps:
                            _prompt_emb = _emb_valid[_ps:_pe]

                            if strip_title_from_mlp:
                                _prompt_ids = _ids_valid[_ps:_pe]
                                _title_idx = _find_title_text_boundary_by_decode(
                                    _prompt_ids, filter_prompt_tokenizer
                                )
                                if _title_idx > 0:
                                    if not hasattr(self, '_strip_title_debug_done'):
                                        _before = filter_prompt_tokenizer.decode(
                                            _prompt_ids[:_title_idx].tolist()
                                        )
                                        _after = filter_prompt_tokenizer.decode(
                                            _prompt_ids[_title_idx:].tolist()
                                        )
                                        print(f"[strip_title_from_mlp] batch={b_idx}, "
                                              f"before_strip={_pe - _ps}, after_strip={_title_idx}, "
                                              f"kept='{_before}', removed='{_after}'")
                                        if b_idx == encoder_hidden_states.shape[0] - 1:
                                            self._strip_title_debug_done = True
                                    _prompt_emb = _prompt_emb[:_title_idx]

                            if not hasattr(self, '_filter_debug_done'):
                                _tok_decoded = filter_prompt_tokenizer.decode(
                                    _ids_valid[_ps:_pe].tolist()
                                )
                                print(f"[TRAIN filter_prompt_only] batch={b_idx}, "
                                      f"valid_len={_ids_valid.shape[0]}, "
                                      f"boundaries=[{_ps}:{_pe}], "
                                      f"extracted_tokens={_pe - _ps}, "
                                      f"char_content='{_ctxt}', "
                                      f"tok_decoded='{_tok_decoded}'")
                                if b_idx == encoder_hidden_states.shape[0] - 1:
                                    self._filter_debug_done = True
                            caps.append(_prompt_emb)
                        else:
                            keep_mask = ids_for_filter[b_idx].ne(image_token_id_for_filter)
                            if attn_for_filter is not None:
                                keep_mask = keep_mask & attn_for_filter[b_idx].bool()
                            caps.append(encoder_hidden_states[b_idx][keep_mask] if torch.any(keep_mask) else encoder_hidden_states[b_idx])
                    else:
                        keep_mask = ids_for_filter[b_idx].ne(image_token_id_for_filter)
                        if attn_for_filter is not None:
                            keep_mask = keep_mask & attn_for_filter[b_idx].bool()
                        if torch.any(keep_mask):
                            _cap = encoder_hidden_states[b_idx][keep_mask]
                        else:
                            _cap = encoder_hidden_states[b_idx]

                        if strip_title_from_mlp and strip_title_tokenizer is not None:
                            _filtered_ids = ids_for_filter[b_idx][keep_mask] if torch.any(keep_mask) else ids_for_filter[b_idx]
                            _cap_before = _cap.shape[0]
                            _cap, _ts, _te = _strip_title_text_from_sequence(
                                _filtered_ids, _cap, strip_title_tokenizer
                            )
                            if not hasattr(self, '_strip_title_nofilt_debug_done') and _ts >= 0:
                                _removed_text = strip_title_tokenizer.decode(
                                    _filtered_ids[_ts:_te].tolist()
                                )
                                print(f"[strip_title(no_filter)] batch={b_idx}, "
                                      f"before={_cap_before}, after={_cap.shape[0]}, "
                                      f"removed_tokens=[{_ts}:{_te}], "
                                      f"removed_text='{_removed_text}'")
                                if b_idx == encoder_hidden_states.shape[0] - 1:
                                    self._strip_title_nofilt_debug_done = True

                        caps.append(_cap)
            else:
                caps = self._trim_by_attention_mask(encoder_hidden_states, enc_attention_mask)

            if te_text_embeds is not None:
                for i in range(len(caps)):
                    if i < len(te_text_embeds) and te_text_embeds[i] is not None:
                        te_emb = te_text_embeds[i].to(device=caps[i].device, dtype=caps[i].dtype)
                        if not hasattr(self, '_dual_te_debug_done'):
                            print(f"[DualTE] sample={i}, mlp_caps={caps[i].shape}, "
                                  f"te_text={te_emb.shape}, "
                                  f"mlp_norm={caps[i].norm(dim=-1).mean():.4f}, "
                                  f"te_norm={te_emb.norm(dim=-1).mean():.4f}")
                        caps[i] = torch.cat([caps[i], te_emb], dim=0)
                if not hasattr(self, '_dual_te_debug_done'):
                    self._dual_te_debug_done = True

            with torch.no_grad():
                target_latents = (
                    vae.encode(pixel_values).latent_dist.mode()
                    - vae.config.shift_factor
                ) * vae.config.scaling_factor

            num_conditions = condition_latents_batch.shape[1]
            cond_latents_list = []
            with torch.no_grad():
                for cond_idx in range(num_conditions):
                    cond_imgs = condition_latents_batch[:, cond_idx]
                    cond_lats = (
                        vae.encode(cond_imgs).latent_dist.mode()
                        - vae.config.shift_factor
                    ) * vae.config.scaling_factor
                    cond_latents_list.append(cond_lats)

            noise = torch.randn_like(target_latents)
            noisy_latents, timesteps, target_velocity = self.acrf_trainer.sample_batch(
                latents=target_latents,
                noise=noise,
                jitter_scale=0.02,
                use_anchor=True,
            )

            batch_size = target_latents.shape[0]
            model_input_list = []
            cap_feats_list = []
            image_noise_mask = []

            for i in range(batch_size):
                img_list = []
                noise_mask = []

                for cond_latents in cond_latents_list:
                    cond_img = cond_latents[i].unsqueeze(1)
                    if self.denoiser.gradient_checkpointing:
                        cond_img = cond_img.requires_grad_(True)
                    img_list.append(cond_img)
                    noise_mask.append(0)

                noisy_img = noisy_latents[i].unsqueeze(1)
                if self.denoiser.gradient_checkpointing:
                    noisy_img = noisy_img.requires_grad_(True)
                img_list.append(noisy_img)
                noise_mask.append(1)

                model_input_list.append(img_list)
                cap_feats_list.append([caps[i]] * (num_conditions + 1))
                image_noise_mask.append(noise_mask)

            timesteps_normalized = (1000 - timesteps) / 1000.0
            timesteps_normalized = timesteps_normalized.to(dtype=torch.bfloat16)

            model_output = self.denoiser(
                x=model_input_list,
                t=timesteps_normalized,
                cap_feats=cap_feats_list,
                image_noise_mask=image_noise_mask,
                siglip_feats=None,
                return_dict=True,
            )

            model_pred_list = model_output.sample
            model_pred = torch.stack(model_pred_list, dim=0).squeeze(2)
            model_pred = -model_pred

            loss = F.mse_loss(model_pred, target_velocity, reduction="mean")
            snr_weights = self._compute_snr_weights(timesteps).to(model_pred.device)
            loss = loss * snr_weights.mean()

            return loss

        elif self.config.denoiser_type == "flux":
            prefix_prompt_embeds = kwargs.pop("prefix_prompt_embeds", None)

            if encoder_hidden_states is not None:
                if prefix_prompt_embeds is not None:
                    encoder_hidden_states = torch.concat(
                        [encoder_hidden_states, prefix_prompt_embeds], dim=1
                    )
            else:
                assert prefix_prompt_embeds is not None
                encoder_hidden_states = prefix_prompt_embeds
            txt_ids = torch.zeros(encoder_hidden_states.shape[1], 3).to(
                encoder_hidden_states.device, dtype=encoder_hidden_states.dtype
            )

            batch = {}
            if "pixel_values" in kwargs:
                batch["pixel_values"] = kwargs.pop("pixel_values")
            else:
                raise ValueError("OminiModel requires 'pixel_values' (target images) in kwargs for training step")

            batch["descriptions"] = kwargs.pop("descriptions", [""] * batch["pixel_values"].shape[0])
            batch["text_mask"] = kwargs.pop("text_mask")
            batch["bboxes"] = kwargs.pop("bboxes")
            batch["condition_latents"] = kwargs.pop("condition_latents")
            batch["condition_types"] = kwargs.pop("condition_types")
            if "char_latent" in kwargs:
                batch['char_latent'] = kwargs.pop("char_latent")
                batch['char_pos'] = kwargs.pop("char_pos")

            accelerator = kwargs.pop("accelerator", None)
            if accelerator is None:
                class MockAccelerator:
                    def __init__(self, device):
                        self.device = device
                        self.is_main_process = True
                accelerator = MockAccelerator(self.denoiser.device)

            return self.denoiser.step(
                batch=batch,
                accelerator=accelerator,
                prompt_embeds=encoder_hidden_states,
                pooled_prompt_embeds=pooled_projections,
                text_ids=txt_ids
            )

        elif self.config.denoiser_type == "sd3":
            prefix_prompt_embeds = kwargs.pop("prefix_prompt_embeds", None)
            if prefix_prompt_embeds is not None:
                encoder_hidden_states = torch.concat(
                    [prefix_prompt_embeds, encoder_hidden_states], dim=1
                )

            return self.denoiser(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                **kwargs,
            )[0]

    def fixed_flux_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict: bool = True,
        controlnet_blocks_repeat: bool = False,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:

        hidden_states = self.denoiser.x_embedder(hidden_states)

        timestep = timestep.to(hidden_states.dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        else:
            guidance = None

        temb = (
            self.denoiser.time_text_embed(timestep, pooled_projections)
            if guidance is None
            else self.denoiser.time_text_embed(timestep, guidance, pooled_projections)
        )
        encoder_hidden_states = self.denoiser.context_embedder(encoder_hidden_states)

        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]

        ids = torch.cat((txt_ids, img_ids), dim=0)
        image_rotary_emb = self.denoiser.pos_embed(ids)
        if (
            joint_attention_kwargs is not None
            and "ip_adapter_image_embeds" in joint_attention_kwargs
        ):
            ip_adapter_image_embeds = joint_attention_kwargs.pop(
                "ip_adapter_image_embeds"
            )
            ip_hidden_states = self.denoiser.encoder_hid_proj(ip_adapter_image_embeds)
            joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})

        for index_block, block in enumerate(self.denoiser.transformer_blocks):
            if torch.is_grad_enabled() and self.denoiser.gradient_checkpointing:

                def create_custom_forward(module, return_dict=None):
                    def custom_forward(*inputs):
                        if return_dict is not None:
                            return module(*inputs, return_dict=return_dict)
                        else:
                            return module(*inputs)

                    return custom_forward

                ckpt_kwargs: Dict[str, Any] = (
                    {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                )
                encoder_hidden_states, hidden_states = (
                    torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        image_rotary_emb,
                        joint_attention_kwargs,
                        **ckpt_kwargs,
                    )
                )

            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            if controlnet_block_samples is not None:
                interval_control = len(self.denoiser.transformer_blocks) / len(
                    controlnet_block_samples
                )
                interval_control = int(np.ceil(interval_control))
                if controlnet_blocks_repeat:
                    hidden_states = (
                        hidden_states
                        + controlnet_block_samples[
                            index_block % len(controlnet_block_samples)
                        ]
                    )
                else:
                    hidden_states = (
                        hidden_states
                        + controlnet_block_samples[index_block // interval_control]
                    )
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        for index_block, block in enumerate(self.denoiser.single_transformer_blocks):
            if torch.is_grad_enabled() and self.denoiser.gradient_checkpointing:

                def create_custom_forward(module, return_dict=None):
                    def custom_forward(*inputs):
                        if return_dict is not None:
                            return module(*inputs, return_dict=return_dict)
                        else:
                            return module(*inputs)

                    return custom_forward

                ckpt_kwargs: Dict[str, Any] = (
                    {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                )
                hidden_states = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    hidden_states,
                    temb,
                    image_rotary_emb,
                    joint_attention_kwargs,
                    **ckpt_kwargs,
                )

            else:
                hidden_states = block(
                    hidden_states=hidden_states,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            if controlnet_single_block_samples is not None:
                interval_control = len(self.denoiser.single_transformer_blocks) / len(
                    controlnet_single_block_samples
                )
                interval_control = int(np.ceil(interval_control))
                hidden_states[:, encoder_hidden_states.shape[1] :, ...] = (
                    hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                    + controlnet_single_block_samples[index_block // interval_control]
                )

        hidden_states = hidden_states[:, encoder_hidden_states.shape[1] :, ...]

        hidden_states = self.denoiser.norm_out(hidden_states, temb)
        output = self.denoiser.proj_out(hidden_states)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
