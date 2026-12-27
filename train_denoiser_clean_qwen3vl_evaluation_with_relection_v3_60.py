import torch._dynamo
import argparse
from omegaconf import OmegaConf

torch._dynamo.config.optimize_ddp = False
from univa.training.configuration_denoise import UnivaTrainingDenoiseConfig
from pathlib import Path
import os
from typing import List, Dict, Callable, Optional
import math
import random
import shutil
from einops import rearrange, repeat
import copy
import json
import deepspeed
from accelerate import Accelerator, DistributedDataParallelKwargs, DistributedType
from accelerate.utils import ProjectConfiguration, set_seed
from univa.models import MODEL_TYPE, UnivaQwen2ForCausalLM

from univa.models.modeling_univa_denoise_tower import UnivaDenoiseTower
from univa.dataset import DATASET_TYPE
from univa.dataset.data_collator import DataCollator, pad_list_of_tensors
from univa.dataset.qwen2vl_dataset import transparent_to_white
from univa.utils.prompter import PROMPT_TYPE, Qwen2Prompter
from univa.utils.constant import SPACIAL_TOKEN, GENERATE_TOKEN
from univa.utils.denoiser_prompt_embedding_flux import (
    encode_prompt,
    _encode_prompt_with_t5,
)
from univa.utils.get_ocr import ocr_with_paddle, draw_boxes, get_ocr_result
from diffusers.pipelines import FluxPipeline
from univa.utils.create_ema import EMAModel, _z3_params_to_fetch
from univa.utils.anyres_util import dynamic_resize
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers.integrations import HfDeepSpeedConfig
from transformers import (
    CLIPTextModel,
    T5EncoderModel,
    CLIPTokenizer,
    T5TokenizerFast,
    AutoImageProcessor,
    PreTrainedTokenizer,
    AutoTokenizer,
    AutoProcessor,
)
from torchvision import transforms
import torch
import torch.nn.functional as F
from diffusers.optimization import get_scheduler
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
)
from contextlib import nullcontext
import wandb

import signal
import sys
import matplotlib.pyplot as plt
import json
from datetime import datetime

from peft import LoraConfig, get_peft_model, TaskType
from copy import deepcopy

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel, Qwen2_5_VLForConditionalGeneration

import numpy as np

import re

import warnings

try:
    from AutoPP.src.flux.generate import generate
    from AutoPP.src.flux.transformer import tranformer_forward
    from AutoPP.src.flux.pipeline_tools import encode_images
    from AutoPP.src.flux.condition import Condition
except ImportError:
    generate = None
    tranformer_forward = None
    encode_images = None
    Condition = None

import base64
from io import BytesIO

try:
    from debug_inference.debug_model_diff import compare_model_parameters
except ImportError:
    compare_model_parameters = None

warnings.filterwarnings("ignore")

GB = 1024 * 1024 * 1024

from PIL import ImageOps

from typing import Tuple, List, Dict, Optional


def parse_qwen_output(generated_text: str) -> dict:
    result = {
        'title': '',
        'background_prompt': '',
        'text_content': [],
        'obj_layout': [],
        'text_layout': []
    }

    title_match = re.search(r'<title>(.*?)</title>', generated_text, re.DOTALL)
    if title_match:
        result['title'] = title_match.group(1).strip()

    prompt_match = re.search(r'<prompt>(.*?)</prompt>', generated_text, re.DOTALL)
    if prompt_match:
        full_prompt_text = prompt_match.group(1).strip()

        result['background_prompt'], locked_text_block = _split_prompt_and_locked_text(full_prompt_text)

        if locked_text_block:
            text_contents = re.findall(r"['\"](.*?)['\"]", locked_text_block)
            result['text_content'] = [text.strip() for text in text_contents if text.strip()]
        else:
            result['background_prompt'] = full_prompt_text

    return result


def parse_reflection_score(response_text: str) -> dict:
    result = {"score": 0, "analysis": "", "suggestion": "格式解析失败，需重新评估"}
    try:
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            result["score"] = int(data.get("score", 0))
            result["analysis"] = data.get("analysis", "")
            result["suggestion"] = data.get("suggestion", "")
            return result
    except json.JSONDecodeError:
        pass

    score_match = re.search(r'"score"\s*:\s*(\d+)', response_text)
    if score_match:
        result["score"] = int(score_match.group(1))
        result["suggestion"] = "未完全按 JSON 输出，通过正则提取分数。"

    return result

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from typing import Tuple, List, Dict, Optional, Any
import json
import re
import ast
import torch
import logging

logger = logging.getLogger(__name__)


def _normalize_text(x: Any) -> str:
    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def _split_prompt_and_locked_text(full_prompt: str) -> Tuple[str, str]:
    if not full_prompt:
        return "", ""

    candidate_patterns = [
        r"(.*?)(标题文字为.*)",
        r"(.*?)(图上文字为.*)",
        r"(.*?)(画面文字为.*)",
        r"(.*?)(文字内容为.*)",
        r"(.*?)(画面内嵌文字为.*)",
    ]
    for pattern in candidate_patterns:
        match = re.search(pattern, full_prompt, re.DOTALL)
        if match:
            editable_prompt = match.group(1).strip(" ，。、,;；\n\t")
            locked_text = match.group(2).strip()
            return editable_prompt, locked_text

    return full_prompt.strip(), ""


def _extract_first_json(raw_text: str) -> Dict[str, Any]:
    if not raw_text:
        raise ValueError("empty model output")

    text = raw_text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    if start < 0:
        raise ValueError(f"no json object found in: {text[:200]}")

    brace_depth = 0
    in_string = False
    escape = False
    end = -1

    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    end = idx + 1
                    break

    if end == -1:
        raise ValueError(f"incomplete json object: {text[:300]}")

    json_text = text[start:end]
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return ast.literal_eval(json_text)


def _call_qwen_json(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    device: str = "cuda",
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 0.95,
    repetition_penalty: float = 1.02,
) -> Tuple[str, Dict[str, Any]]:
    text_input = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text_input], return_tensors="pt")
    model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

    do_sample = temperature > 1e-6

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs.get("attention_mask", None),
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-5) if do_sample else None,
            top_p=top_p if do_sample else None,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    gen_ids = generated_ids[0][model_inputs["input_ids"].shape[1]:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    data = _extract_first_json(raw_text)
    return raw_text, data

from typing import Any


def _normalize_copy_text(s: Any) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"[\s\"'“”‘’，。,；;：:！!？?\-—_·]", "", s)
    return s


def _parse_generation_constraints_from_instruction(generation_instruction: str) -> Dict[str, Any]:
    result = {
        "product_title": "",
        "copy_candidates": [],
        "max_copy_num": 3,
    }
    if not generation_instruction:
        return result

    text = generation_instruction

    m_title = re.search(r"产品标题(.*?)生成产品标语", text, re.DOTALL)
    if m_title:
        result["product_title"] = m_title.group(1).strip()

    m_cands = re.search(r"产品文案候选集(\[.*?\])中选择", text, re.DOTALL)
    if m_cands:
        raw_list = m_cands.group(1).strip()
        try:
            result["copy_candidates"] = list(ast.literal_eval(raw_list))
        except Exception:
            pass

    m_num = re.search(r"不超过(\d+)篇文案", text)
    if m_num:
        result["max_copy_num"] = int(m_num.group(1))

    return result


def _validate_and_canonicalize_selected_copies(
    selected_copies: List[str],
    candidate_copies: List[str],
    max_copy_num: int = 3
) -> Dict[str, Any]:
    candidate_copies = candidate_copies or []
    selected_copies = selected_copies or []

    norm2cand = {}
    for c in candidate_copies:
        norm = _normalize_copy_text(c)
        norm2cand.setdefault(norm, []).append(c)

    canonical = []
    unmatched = []

    for s in selected_copies:
        s = str(s).strip()
        if not s:
            continue

        s_norm = _normalize_copy_text(s)

        matched = None

        if s_norm in norm2cand and len(norm2cand[s_norm]) == 1:
            matched = norm2cand[s_norm][0]
        else:
            fuzzy_hits = []
            for cand in candidate_copies:
                cand_norm = _normalize_copy_text(cand)
                if s_norm and (s_norm in cand_norm or cand_norm in s_norm):
                    fuzzy_hits.append(cand)
            fuzzy_hits = list(dict.fromkeys(fuzzy_hits))
            if len(fuzzy_hits) == 1:
                matched = fuzzy_hits[0]

        if matched is None:
            unmatched.append(s)
        else:
            if matched not in canonical:
                canonical.append(matched)

    is_valid = (len(unmatched) == 0 and len(canonical) <= max_copy_num)

    return {
        "is_valid": is_valid,
        "canonical": canonical,
        "unmatched": unmatched,
        "exceed_limit": len(canonical) > max_copy_num,
    }


def _serialize_text_content_block(text_content: List[str]) -> str:
    if not text_content:
        return ""
    return "标题文字为" + ",".join([f"'{x}'" for x in text_content]) + "。"


def _strip_text_block_from_prompt(prompt: str) -> str:
    prompt = _normalize_text(prompt)
    if not prompt:
        return ""

    prompt = re.sub(
        r"(，|,|。|\.)?\s*(标题文字为|图上文字为|画面文字为|文字内容为|画面内嵌文字为).*?$",
        "",
        prompt,
        flags=re.DOTALL
    ).strip(" ，。,.;；")

    return prompt


def _validate_and_canonicalize_selected_copies(
    selected_copies,
    candidate_copies,
    max_copy_num: int = 3
) -> Dict[str, Any]:
    candidate_copies = candidate_copies or []
    selected_copies = selected_copies or []

    def _norm(x):
        x = str(x).strip()
        x = re.sub(r"\s+", "", x)
        x = x.replace("“", "").replace("”", "").replace("'", "").replace('"', "")
        x = x.replace("，", "").replace(",", "").replace("。", "")
        return x

    norm_to_raw = {}
    for c in candidate_copies:
        norm_to_raw[_norm(c)] = c

    canonical = []
    unmatched = []

    for s in selected_copies:
        s = str(s).strip()
        if not s:
            continue

        s_norm = _norm(s)
        if s_norm in norm_to_raw:
            mapped = norm_to_raw[s_norm]
            if mapped not in canonical:
                canonical.append(mapped)
            continue

        hits = []
        for c in candidate_copies:
            c_norm = _norm(c)
            if s_norm and (s_norm in c_norm or c_norm in s_norm):
                hits.append(c)

        hits = list(dict.fromkeys(hits))
        if len(hits) == 1:
            if hits[0] not in canonical:
                canonical.append(hits[0])
        else:
            unmatched.append(s)

    canonical = canonical[:max_copy_num]

    return {
        "is_valid": (len(unmatched) == 0 and len(canonical) > 0 and len(canonical) <= max_copy_num),
        "canonical": canonical,
        "unmatched": unmatched,
        "exceed_limit": len(canonical) > max_copy_num,
    }


def _title_copy_redundancy_stats(title: str, text_content: List[str]) -> Dict[str, Any]:
    title = _normalize_text(title)
    title_norm = _normalize_copy_text(title)
    text_content = text_content or []

    redundant_phrases = []
    overlap_ratios = []

    for c in text_content:
        c = str(c).strip()
        if not c:
            continue
        c_norm = _normalize_copy_text(c)
        if not c_norm:
            continue

        contained = (c_norm in title_norm) or (title_norm in c_norm)

        common_chars = sum(1 for ch in set(c_norm) if ch in title_norm)
        overlap_ratio = common_chars / max(len(set(c_norm)), 1)
        overlap_ratios.append(overlap_ratio)

        if contained or overlap_ratio >= 0.6:
            redundant_phrases.append(c)

    return {
        "overlap_count": len(redundant_phrases),
        "max_overlap_ratio": max(overlap_ratios) if overlap_ratios else 0.0,
        "redundant_phrases": redundant_phrases,
    }


def _score_micro_adjustment(title: str, prompt: str, text_content: List[str], max_copy_num: int = 3) -> int:
    adj = 0

    title = _normalize_text(title)
    prompt = _strip_text_block_from_prompt(_normalize_text(prompt))
    text_content = text_content or []

    title_len = len(title)
    if title_len <= 12:
        adj += 1
    elif title_len >= 22:
        adj -= 1
    elif title_len >= 28:
        adj -= 2

    copy_num = len(text_content)
    if copy_num == 0:
        adj -= 2
    elif copy_num == 1:
        adj -= 1
    elif 2 <= copy_num <= max_copy_num:
        adj += 1

    visual_markers = [
        "自然光", "灯光", "光线", "浅景深", "景深", "阴影", "色调", "构图",
        "台面", "橱柜", "展台", "材质", "玻璃", "金属", "木质", "植物",
        "背景", "氛围", "现代", "简约", "陈列", "商业摄影", "反射", "纹理"
    ]
    richness = sum(1 for k in visual_markers if k in prompt)

    if richness >= 8:
        adj += 1
    elif richness <= 3:
        adj -= 1

    adj = max(-3, min(3, adj))

    redundancy = _title_copy_redundancy_stats(title=title, text_content=text_content)
    overlap_count = redundancy["overlap_count"]
    max_overlap_ratio = redundancy["max_overlap_ratio"]

    if overlap_count >= 2:
        adj -= 2
    elif overlap_count == 1:
        adj -= 1

    if max_overlap_ratio >= 0.85:
        adj -= 1

    return adj


def reflection_and_correction_loop(
    model,
    tokenizer,
    initial_output: str,
    generation_instruction: str = "",
    extra_source_context: Optional[Dict[str, Any]] = None,
    max_retries: int = 4,
    pass_score: int = 88,
    device: str = "cuda"
) -> Tuple[str, List[Dict[str, Any]]]:
    title_match = re.search(r"<title>(.*?)</title>", initial_output, re.DOTALL)
    current_title = title_match.group(1).strip() if title_match else ""

    parsed_initial = parse_qwen_output(initial_output)
    current_prompt = parsed_initial.get("background_prompt", "") or ""
    current_prompt = _strip_text_block_from_prompt(current_prompt)

    current_text_content = parsed_initial.get("text_content", []) or []

    generation_constraints = _parse_generation_constraints_from_instruction(generation_instruction)
    product_title_from_instruction = generation_constraints.get("product_title", "")
    candidate_copy_list = generation_constraints.get("copy_candidates", []) or []
    max_copy_num = int(generation_constraints.get("max_copy_num", 3))

    init_copy_check = _validate_and_canonicalize_selected_copies(
        selected_copies=current_text_content,
        candidate_copies=candidate_copy_list,
        max_copy_num=max_copy_num
    )
    if init_copy_check["canonical"]:
        current_text_content = init_copy_check["canonical"]

    source_context: Dict[str, str] = {}
    if generation_instruction:
        source_context["generation_instruction"] = _normalize_text(generation_instruction)
    if product_title_from_instruction:
        source_context["product_title"] = _normalize_text(product_title_from_instruction)
    if candidate_copy_list:
        source_context["candidate_copy_list"] = " | ".join(candidate_copy_list)
    source_context["max_copy_num"] = str(max_copy_num)

    if extra_source_context is not None:
        for key, value in extra_source_context.items():
            value = _normalize_text(value)
            if value:
                source_context[str(key)] = value

    logger.info("=== 🌀 启动新版反思与修正循环（图内文字锁定，不允许修改） ===")
    logger.info(f"初始 Title: {current_title}")
    logger.info(f"初始 Background Prompt: {current_prompt}")
    logger.info(f"初始 Text Content: {current_text_content}")
    logger.info(f"Source Context Keys: {list(source_context.keys())}")

    history_records: List[Dict[str, Any]] = []

    best_record: Dict[str, Any] = {
        "score": -1,
        "title": current_title,
        "prompt": current_prompt,
        "text_content": current_text_content,
        "analysis": "initial candidate",
    }

    def build_final_output(title: str, prompt: str, text_content: List[str]) -> str:
        prompt = _strip_text_block_from_prompt(_normalize_text(prompt))
        if not prompt.startswith("画面场景为"):
            prompt = f"画面场景为{prompt}"

        text_content = text_content[:max_copy_num]
        text_block = _serialize_text_content_block(text_content)

        if text_block:
            full_prompt = f"{prompt}，{text_block}"
        else:
            full_prompt = prompt

        return f"<title>{title.strip()}</title><prompt>{full_prompt}</prompt>"

    def is_better_candidate(score: int, title: str, prompt: str, text_content: List[str], best: Dict[str, Any]) -> bool:
        return score > int(best["score"])

    def run_review(title: str, prompt: str, text_content: List[str]) -> Dict[str, Any]:
        payload = {
            "source_context": source_context,
            "constraints": {
                "product_title": product_title_from_instruction,
                "candidate_copy_list": candidate_copy_list,
                "max_copy_num": max_copy_num,
            },
            "candidate": {
                "title": title,
                "background_prompt": prompt,
                "selected_copies": text_content,
            }
        }

        review_instruction = (
            "你现在扮演电商广告创意审校器（critic）。\n"
            "请你评估当前候选广告的三个部分：\n"
            "1. title（外部产品标语）\n"
            "2. background_prompt（生图背景提示词）\n"
            "3. selected_copies（图内展示文案）\n\n"

            "【重要原则】\n"
            "1. selected_copies 是锁定项，必须与当前输入保持一致，后续不得重选、改写、增删，也不需要重新提议。\n"
            "2. background_prompt 可以很详细，细节丰富本身不是缺点。只要视觉上连贯、可执行、适合广告图生成，就应该加分。\n"
            "3. 你要鼓励 background_prompt 增加这些元素：场景、陈列方式、桌面/展台材质、构图、光线、景深、色调、氛围、配景、镜头语言。\n"
            "4. title 应该更像产品标语，而不是机械重复商品名。\n"
            "5. selected_copies 必须来自 candidate_copy_list，数量不得超过 max_copy_num，且尽量与 title 分工互补、不要重复。\n"
            "6. 如果 title 明显直接复述了 selected_copies 中的某条或多条文案，应视为重复与角色混乱，必须扣分；title 应更像外部广告标语，而不是把图内卖点再说一遍。\n\n"

            "【评分维度】总分 100，必须输出整数：\n"
            "1. source_faithfulness: 0-20\n"
            "   是否忠实于原始商品和任务，不出现无依据卖点或幻觉。\n"
            "2. slogan_quality: 0-20\n"
            "   title 是否像一句合格的广告标语，简洁、有记忆点、适合外部展示。\n"
            "3. copy_selection_quality: 0-20\n"
            "   图内文字是否来自候选集、数量合法、且与 title 有合理分工。\n"
            "4. prompt_richness_and_executability: 0-30\n"
            "   background_prompt 是否细节丰富、画面具体、适合高质量商品广告图生成。\n"
            "5. modality_division_and_nonredundancy: 0-10\n"
            "   title / selected_copies / prompt 三者是否分工明确、避免重复。如果 title 与 selected_copies 存在明显复述、包含关系或高语义重合，这一项不得高于 5。\n\n"

            "【打分纪律】\n"
            "1. 禁止把 75, 80、85 当成默认安全分。\n"
            "2. 如果 rewrite 后 title 或 background_prompt 发生变化，你必须重新评估，分数通常也应随之变化；只有在质量几乎等价时，才允许相同分数。\n"
            "3. 请尽量使用更细粒度的整数分数，不要大量集中在 75, 80、85。\n\n"

            "【输出要求】\n"
            "只输出 JSON，不要输出任何额外文本。格式如下：\n"
            "{\n"
            '  "score": 0,\n'
            '  "subscores": {\n'
            '    "source_faithfulness": 0,\n'
            '    "slogan_quality": 0,\n'
            '    "copy_selection_quality": 0,\n'
            '    "prompt_richness_and_executability": 0,\n'
            '    "modality_division_and_nonredundancy": 0\n'
            "  },\n"
            '  "analysis": "中文简述主要问题",\n'
            '  "major_issues": ["最多3条"],\n'
            '  "edit_plan": {\n'
            '    "title_action": "keep/light_edit/rewrite",\n'
            '    "prompt_action": "keep/expand/rewrite",\n'
            '    "copy_action": "keep",\n'
            '    "must_keep": ["必须保留的信息"],\n'
            '    "must_avoid": ["必须避免的问题"],\n'
            '    "prompt_additions": ["prompt可以补充的视觉细节"],\n'
            '    "copy_strategy": "图内文案固定保留，不允许修改"\n'
            "  }\n"
            "}\n\n"
            f"现在评审以下输入：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

        messages = [
            {"role": "system", "content": "你是一个严谨的广告审校器，只能输出合法 JSON。"},
            {"role": "user", "content": review_instruction}
        ]

        raw_text, data = _call_qwen_json(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            device=device,
            max_new_tokens=1024,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.02,
        )

        subscores = data.get("subscores", {})
        base_score = int(
            int(subscores.get("source_faithfulness", 0)) +
            int(subscores.get("slogan_quality", 0)) +
            int(subscores.get("copy_selection_quality", 0)) +
            int(subscores.get("prompt_richness_and_executability", 0)) +
            int(subscores.get("modality_division_and_nonredundancy", 0))
        )

        micro_adj = _score_micro_adjustment(
            title=title,
            prompt=prompt,
            text_content=text_content,
            max_copy_num=max_copy_num
        )

        calc_score = max(0, min(100, base_score + micro_adj))

        model_score = int(data.get("score", calc_score))
        if abs(model_score - calc_score) > 2:
            final_score = calc_score
        else:
            final_score = model_score

        data["base_score"] = base_score
        data["micro_adjustment"] = micro_adj
        data["score"] = final_score
        data["_raw_text"] = raw_text
        return data

    def run_rewrite(title: str, prompt: str, text_content: List[str], review_data: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "source_context": source_context,
            "constraints": {
                "product_title": product_title_from_instruction,
                "candidate_copy_list": candidate_copy_list,
                "max_copy_num": max_copy_num,
            },
            "candidate_before_edit": {
                "title": title,
                "background_prompt": prompt,
                "selected_copies": text_content,
            },
            "critic_result": {
                "score": review_data.get("score", 0),
                "analysis": review_data.get("analysis", ""),
                "major_issues": review_data.get("major_issues", []),
                "edit_plan": review_data.get("edit_plan", {}),
            }
        }
        rewrite_instruction = (
            "你现在扮演电商广告创意编辑器（editor）。\n"
            "请基于 source_context、constraints 和 critic_result，对候选广告进行改写。\n\n"

            "【你的编辑目标】\n"
            "1. new_title：生成更像广告标语的外部标题，可轻改或重写，但必须忠实商品。\n"
            "2. new_prompt：重点增强背景 prompt，允许大幅扩写细节，使画面更丰富、更有广告感。\n"
            "3. 图内文字 selected_copies 为锁定项，必须原样保留，不允许修改、重排、增删或重选。\n\n"

            "【硬规则】\n"
            "1. new_prompt 必须是纯背景提示词，绝对不能包含“标题文字为...”或任何图内文案块。\n"
            "2. 图内文字必须与输入的 selected_copies 完全一致，不允许改写、拼接、缩写、重排、增删或重选。\n"
            "3. title 不要机械重复产品全称，不要和图内文案高度重复。\n"
            "4. prompt 要尽量补足：商品陈列方式、桌面/展台材质、构图、灯光、色调、景深、背景配景、镜头感、商业摄影氛围。\n"
            "5. 不要在 prompt 里重复图内文字，不要把文案写进背景 prompt。\n"
            "6. 禁止添加 source_context 没有支持的新商品事实。\n\n"

            "【输出要求】\n"
            "只输出 JSON，不要输出任何额外文本。格式如下：\n"
            "{\n"
            '  "new_title": "",\n'
            '  "new_prompt": "",\n'
            '  "edit_summary": "中文简述本轮修改",\n'
            '  "checklist": {\n'
            '    "used_only_source_facts": true,\n'
            '    "title_is_slogan_like": true,\n'
            '    "prompt_is_pure_background_prompt": true,\n'
            '    "copies_unchanged": true\n'
            "  }\n"
            "}\n\n"
            f"现在执行编辑：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

        messages = [
            {"role": "system", "content": "你是一个严谨的广告编辑器，只能输出合法 JSON。"},
            {"role": "user", "content": rewrite_instruction}
        ]

        raw_text, data = _call_qwen_json(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            device=device,
            max_new_tokens=1024,
            temperature=0.35,
            top_p=0.9,
            repetition_penalty=1.03,
        )
        data["_raw_text"] = raw_text
        return data

    for attempt in range(max_retries):
        logger.info(f"\n--- 🔍 第 {attempt + 1}/{max_retries} 次 review ---")
        review_data = run_review(current_title, current_prompt, current_text_content)
        current_score = int(review_data.get("score", 0))
        current_analysis = review_data.get("analysis", "")

        logger.info(f"当前得分: {current_score}")
        logger.info(f"当前分析: {current_analysis}")

        history_item: Dict[str, Any] = {
            "attempt": attempt + 1,
            "candidate_before_review": {
                "title": current_title,
                "prompt": current_prompt,
                "text_content": current_text_content,
            },
            "review": review_data,
        }

        if is_better_candidate(current_score, current_title, current_prompt, current_text_content, best_record):
            best_record = {
                "score": current_score,
                "title": current_title,
                "prompt": current_prompt,
                "text_content": current_text_content,
                "analysis": current_analysis,
            }

        if current_score >= pass_score:
            logger.info("✅ 达到阈值，提前结束。")
            history_records.append(history_item)
            break

        logger.info(f"--- ✍️ 第 {attempt + 1}/{max_retries} 次 rewrite ---")
        rewrite_data = run_rewrite(current_title, current_prompt, current_text_content, review_data)

        new_title = _normalize_text(rewrite_data.get("new_title", current_title)) or current_title

        redundancy_after_rewrite = _title_copy_redundancy_stats(
            title=new_title,
            text_content=new_text_content if 'new_text_content' in locals() else current_text_content
        )

        if redundancy_after_rewrite["overlap_count"] >= 2 or redundancy_after_rewrite["max_overlap_ratio"] >= 0.85:
            new_title = current_title

        new_prompt = _normalize_text(rewrite_data.get("new_prompt", current_prompt)) or current_prompt
        new_prompt = _strip_text_block_from_prompt(new_prompt)

        if len(new_prompt) < 8:
            new_prompt = current_prompt

        new_text_content = current_text_content

        logger.info(f"改写后 Title: {new_title}")
        logger.info(f"改写后 Prompt: {new_prompt}")
        logger.info(f"改写后 Text Content: {new_text_content}")

        history_item["rewrite"] = rewrite_data
        history_item["candidate_after_rewrite"] = {
            "title": new_title,
            "prompt": new_prompt,
            "text_content": new_text_content,
        }
        history_records.append(history_item)

        current_title = new_title
        current_prompt = new_prompt
        current_text_content = new_text_content

    final_output = build_final_output(
        title=best_record["title"],
        prompt=best_record["prompt"],
        text_content=best_record["text_content"],
    )

    logger.info(f"\n=== 🏆 采用最高分候选，得分: {best_record['score']} ===")
    logger.info(f"最终输出: {final_output}")

    return final_output, history_records


def preprocess_image_for_zimage(image_path, size=(800, 800), device="cuda", dtype=torch.float16):
    if isinstance(image_path, str):
        condition_image = Image.open(image_path).convert('RGBA')
        alpha = condition_image.split()[3]
        mask = condition_image.split()[-1].point(lambda a: 255 if a >= 200 else 0)
        background = Image.new('RGBA', condition_image.size, (0, 0, 0, 255))
        background.paste(condition_image, (0, 0), mask)
        image = background.convert('RGB')
    else:
        image = image_path
    w, h = image.size
    if abs(w/h - size[0]/size[1]) > 0.02:
        if size[0]/w > size[1]/h:
            pad = int((size[0] * h / size[1] - w)/2)
            image = ImageOps.expand(image, border=(pad, 0, pad, 0))
        else:
            pad = int((size[1] * w / size[0] - h)/2)
            image = ImageOps.expand(image, border=(0, pad, 0, pad))
    image = image.resize(size, Image.LANCZOS)
    condition = image
    transform_fn = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img_tensor = transform_fn(image).unsqueeze(0)
    return img_tensor.to(device=device, dtype=dtype), condition


@torch.no_grad()
def encode_latents_for_zimage(pipeline, image_tensor, device, dtype):
    vae_dtype = next(pipeline.vae.parameters()).dtype
    image_tensor = image_tensor.to(dtype=vae_dtype)
    image_tensor = (pipeline.vae.encode(image_tensor).latent_dist.mode() - pipeline.vae.config.shift_factor
                    ) * pipeline.vae.config.scaling_factor
    return image_tensor.to(device=device, dtype=dtype)


def retrieve_timesteps_for_zimage(
        scheduler,
        num_inference_steps=None,
        device=None,
        timesteps=None,
        sigmas=None,
        **kwargs,
):
    import inspect
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed.")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(f"Scheduler {scheduler.__class__} does not support custom timesteps.")
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(f"Scheduler {scheduler.__class__} does not support custom sigmas.")
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def draw_text(bbox, text, draw, font_path):
    x1, y1, x2, y2, x3, y3  , x4, y4 = bbox

    box_width = min(abs(x4-x1), abs(x3-x2))
    box_height = min(abs(y2-y1), abs(y4-y3))

    if box_width>=box_height:
        num_chars = len(text)
        font_size = int(box_height * 0.8)

        while True:
            try:
                font = ImageFont.truetype(font_path, font_size)
            except IOError:
                return None

            text_width = draw.textlength(text, font=font)

            if num_chars > 1:
                char_spacing = (box_width - text_width) / (num_chars - 1)
                if char_spacing < 0:
                    font_size -= 1
                    if font_size <= 5:
                        return None
                    continue
                delta_y = (y4-y1)/(num_chars-1)
            else:
                char_spacing = 0
                delta_y = 0
            break

        height_ratio = (1 - font_size / box_height) / 2
        offset_x = (x2 - x1) * height_ratio
        offset_y = (y2 - y1) * height_ratio

        current_x = x1 + offset_x
        char_y = y1 + offset_y

        for char in text:
            char_width = draw.textlength(char, font=font)
            char_x = current_x
            char_y = char_y+delta_y
            draw.text((char_x, char_y), char, font=font, fill="white")
            current_x += char_width + char_spacing
    else:
        font_size = int(box_width * 0.8)

        while True:
            try:
                font = ImageFont.truetype(font_path, font_size)
            except IOError:
                return None

            text_width = draw.textlength(text, font=font)
            num_chars = len(text)
            if num_chars > 1:
                char_spacing = (box_height - text_width) / (num_chars - 1)
                if char_spacing < 0:
                    font_size -= 1
                    if font_size <= 5:
                        return None
                    continue
                delta_x = (x2-x1)/(num_chars-1)
            else:
                char_spacing = 0
                delta_x = 0
            break

        width_ratio = (1 - font_size / box_width) / 2
        offset_x = (x4 - x1) * width_ratio
        offset_y = (y4 - y1) * width_ratio

        current_y = y1 + offset_y
        char_x = x1 + offset_x

        for char in text:
            char_width = draw.textlength(char, font=font)
            char_x = char_x + delta_x
            char_y = current_y
            draw.text((char_x, char_y), char, font=font, fill="white")
            current_y += char_width + char_spacing


def visualize_ocr_results(ocr_results, image_width, image_height, font_path=os.environ.get("OCR_FONT_PATH", "DejaVuSans.ttf")):
    image = Image.new("RGB", (image_width, image_height), "black")
    draw = ImageDraw.Draw(image)

    text_layout = ocr_results["text_layout"]
    text_content = ocr_results["text_content"]

    for _, (bbox_4, text) in enumerate(zip(text_layout, text_content)):
        print("box: ", bbox_4, "text: ", text)
        xmin, ymin, xmax, ymax = bbox_4
        bbox_8 = [xmin, ymin, xmin, ymax, xmax, ymax, xmax, ymin]
        draw_text(bbox_8, text, draw, font_path)
    return image


def save_loss_data_and_plot():
    global loss_history, loss_save_dir

    if not loss_save_enabled or not loss_history['iterations']:
        return

    os.makedirs(loss_save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_file = os.path.join(loss_save_dir, f"loss_data_{timestamp}.json")

    with open(data_file, 'w') as f:
        json.dump(loss_history, f, indent=2)

    print(f"损失数据已保存到: {data_file}")

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(loss_history['iterations'], loss_history['total_loss'], 'b-', linewidth=1)
    plt.title('Total Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(loss_history['iterations'], loss_history['lm_loss'], 'g-', linewidth=1)
    plt.title('Language Model Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(loss_history['iterations'], loss_history['diff_loss'], 'r-', linewidth=1)
    plt.title('Diffusion Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_file = os.path.join(loss_save_dir, f"loss_curves_{timestamp}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"损失曲线已保存到: {plot_file}")


def signal_handler(signum, frame):
    print("\n检测到中断信号，正在保存损失数据...")
    save_loss_data_and_plot()
    print("损失数据保存完成，程序退出。")
    sys.exit(0)


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(
                    f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}"
                )
                raise NotImplementedError
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {
        k: t
        for k, t in named_params
        if any(key_match in k for key_match in keys_to_match)
    }
    to_return = {
        k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()
    }
    return to_return


def gather_zero3ema(accelerator, ema_model):
    model_to_save = (
        ema_model.model.module
        if hasattr(ema_model.model, "module")
        else ema_model.model
    )
    model_state_dict = {}
    for k, v in model_to_save.named_parameters():
        params_to_fetch = _z3_params_to_fetch([v])
        with deepspeed.zero.GatheredParameters(
            params_to_fetch, enabled=len(params_to_fetch) > 0
        ):
            vv = v.data.cpu()
            model_state_dict[k] = vv
    return model_state_dict


def pad_x_and_mask(model_input, attention_mask=None, max_h=None, max_w=None):
    if attention_mask is None:
        attention_mask = [None] * len(model_input)
    batch_attention_mask = None
    max_h = max(t.shape[2] for t in model_input) if max_h is None else max_h
    max_w = max(t.shape[3] for t in model_input) if max_w is None else max_w

    padded_list = []
    padded_mask_list = []
    for t, m in zip(model_input, attention_mask):
        _, _, h, w = t.shape
        pad_h = max_h - h
        pad_w = max_w - w
        padded = F.pad(t, pad=(0, pad_w, 0, pad_h), mode="constant", value=0)
        padded_list.append(padded)
        if m is not None:
            m = m[:, :1]
            m = F.pad(m, pad=(0, pad_w, 0, pad_h), mode="constant", value=0)
        padded_mask_list.append(m)
    batch_model_input = torch.cat(padded_list, dim=0)
    if padded_mask_list[0] is not None:
        batch_attention_mask = torch.cat(padded_mask_list, dim=0)
    return batch_model_input, batch_attention_mask


def build_validation_info(args):
    base_eval_prompts = []
    base_eval_image_paths = []
    base_phase_names = []
    if args.dataset_config.validation_t2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_t2i_prompt)
        base_eval_image_paths.append(None)
        base_phase_names.append("vlm->generate image")
    if args.dataset_config.validation_it2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_it2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_image_path)
        base_phase_names.append("vlm->reconstruct image")
    if args.dataset_config.validation_iit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_iit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_iit2i_path)
        base_phase_names.append("vlm->fusion 2 images")
    if args.dataset_config.validation_cannyt2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_cannyt2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_cannyt2i_path)
        base_phase_names.append("vlm->generate image based on canny")
    if args.dataset_config.validation_it2canny_prompt:
        base_eval_prompts.append(args.dataset_config.validation_it2canny_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_it2canny_path)
        base_phase_names.append("vlm->generate canny")
    if args.dataset_config.validation_poset2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_poset2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_poset2i_path)
        base_phase_names.append("vlm->generate image based on pose")
    if args.dataset_config.validation_it2pose_prompt:
        base_eval_prompts.append(args.dataset_config.validation_it2pose_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_it2pose_path)
        base_phase_names.append("vlm->generate pose")
    if args.dataset_config.validation_NIKEit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_NIKEit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_NIKEit2i_path)
        base_phase_names.append("vlm->edit nike")

    if args.dataset_config.validation_TRANSFERit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_TRANSFERit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_TRANSFERit2i_path)
        base_phase_names.append("vlm->transfer")

    if args.dataset_config.validation_EXTRACTit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_EXTRACTit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_EXTRACTit2i_path)
        base_phase_names.append("vlm->extract")
    if args.dataset_config.validation_TRYONit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_TRYONit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_TRYONit2i_path)
        base_phase_names.append("vlm->try on")

    if args.dataset_config.validation_REPLACEit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_REPLACEit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_REPLACEit2i_path)
        base_phase_names.append("vlm->replace")

    if args.dataset_config.validation_DETit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_DETit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_DETit2i_path)
        base_phase_names.append("vlm->detect")

    if args.dataset_config.validation_SEGit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_SEGit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_SEGit2i_path)
        base_phase_names.append("vlm->segment")

    if args.dataset_config.validation_REFiit2i_prompt:
        base_eval_prompts.append(args.dataset_config.validation_REFiit2i_prompt)
        base_eval_image_paths.append(args.dataset_config.validation_REFiit2i_path)
        base_phase_names.append("vlm->transfer based on ref-style ")
    return base_eval_prompts, base_eval_image_paths, base_phase_names


def create_ema_model(
    accelerator,
    args,
    resume_checkpoint_path,
    model_cls,
    model_config,
    ema_model_state_dict,
    ds_config=None,
    train_model=None
):
    ds_config["train_micro_batch_size_per_gpu"] = args.dataset_config.batch_size
    ds_config["fp16"]["enabled"] = False
    ds_config["bf16"]["enabled"] = False
    ds_config["gradient_accumulation_steps"] = (
        args.training_config.gradient_accumulation_steps
    )
    ds_config["train_batch_size"] = (
        args.dataset_config.batch_size
        * args.training_config.gradient_accumulation_steps
        * accelerator.num_processes
    )

    accelerator.print(f"EMA deepspeed config {ds_config}")
    if train_model is not None:
        test_model = deepcopy(train_model)
        test_model.eval().requires_grad_(False)
        test_model.to(accelerator.device)
        ema_model = EMAModel(
            test_model,
            decay=args.training_config.ema_decay,
            model_cls=model_cls,
            model_config=model_config,
        )
        accelerator.print(
            f"EMAModel finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
        )
        accelerator.print(f"Successully deepcopy EMAModel from model")
    else:
        if resume_checkpoint_path:
            ema_model_path = os.path.join(resume_checkpoint_path, "model_ema")
            if os.path.exists(ema_model_path):
                ema_model = EMAModel.from_pretrained(ema_model_path, model_cls=model_cls)

                ema_model.model.eval().requires_grad_(False)
                ema_model.model.to(accelerator.device)

                accelerator.print(f"Successully resume EMAModel from {ema_model_path}")
        else:
            model = model_cls.from_pretrained(
                args.model_config.ema_pretrained_lvlm_name_or_path,
                torch_dtype=torch.float32,
            )

            if args.model_config.exchange_pretrained_qwen_model:
                print('-'*50)
                print('exchange qwen_model')
                print(args.model_config.pretrained_qwen_model_path)
                pretrained_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_config.pretrained_qwen_model_path)
                pretrained_model2 = Qwen2_5_VLModel.from_pretrained(args.model_config.pretrained_qwen_model_path)
                model.model = pretrained_model2
                model.visual = pretrained_model.visual
                model.lm_head = pretrained_model.lm_head

            accelerator.print(
                f"model_cls.from_pretrained finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
            )
            model.eval().requires_grad_(False)
            model.to(accelerator.device)
            ema_model = EMAModel(
                model,
                decay=args.training_config.ema_decay,
                model_cls=model_cls,
                model_config=model_config,
            )
            accelerator.print(
                f"EMAModel finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
            )
            accelerator.print(f"Successully deepcopy EMAModel from model")
    return ema_model


class Logger(object):
    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'a')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main(args: UnivaTrainingDenoiseConfig, attn_implementation="sdpa"):
    global loss_history, loss_save_enabled, loss_save_dir

    loss_save_enabled = args.training_config.save_loss_history
    loss_save_dir = args.training_config.loss_save_dir

    logging_dir = Path(
        args.training_config.output_dir, args.training_config.logging_dir
    )
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.training_config.output_dir, logging_dir=logging_dir
    )
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.training_config.gradient_accumulation_steps,
        mixed_precision=args.training_config.mixed_precision,
        log_with=args.training_config.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs],
    )

    set_seed(args.training_config.seed, device_specific=True)

    if accelerator.is_main_process:
        if args.training_config.output_dir is not None:
            os.makedirs(args.training_config.output_dir, exist_ok=True)

            log_file = os.path.join(args.training_config.output_dir, "screen_output.txt")
            sys.stdout = Logger(log_file, sys.stdout)
            sys.stderr = Logger(log_file, sys.stderr)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    elif accelerator.mixed_precision == "no":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resume_checkpoint_path = None
    if args.training_config.resume_from_checkpoint:
        if args.training_config.resume_from_checkpoint != "latest":
            path = os.path.basename(args.training_config.resume_from_checkpoint)
        else:
            dirs = os.listdir(args.training_config.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.training_config.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.training_config.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            resume_checkpoint_path = os.path.join(args.training_config.output_dir, path)
            global_step = int(path.split("-")[1])
            initial_global_step = global_step

    else:
        initial_global_step = 0

    dataset_type = args.dataset_config.dataset_type
    model_class = MODEL_TYPE[dataset_type]
    dataset_class = DATASET_TYPE[dataset_type]
    print(
        f"dataset_type: {dataset_type}, model_class: {model_class}, dataset_class: {dataset_class}"
    )
    if args.model_config.compile_flux:
        from univa.utils.compile_utils.compile_flux import (
            CompiledFluxTransformerBlock,
            CompiledFluxSingleTransformerBlock,
            CompiledAdaLayerNormContinuous,
            CompiledCombinedTimestepTextProjEmbeddings,
            CompiledFluxPosEmbed,
        )
    if args.model_config.compile_qwen2p5vl:
        from univa.utils.compile_utils.compile_qwen2p5vl import (
            CompiledQwen2_5_VLDecoderLayer,
            CompiledQwen2_5_VLPatchMerger,
            CompiledQwen2_5_VLVisionBlock,
            CompiledQwen2_5_VisionPatchEmbed,
            CompiledQwen2_5_VisionRotaryEmbedding,
            CompiledQwen2_5_VLRotaryEmbedding,
        )
    lvlm_model = model_class.from_pretrained(
        args.model_config.pretrained_lvlm_name_or_path,
        attn_implementation=attn_implementation,
    )

    if args.model_config.exchange_pretrained_qwen_model:
        print('-'*50)
        print('exchange qwen_model')
        print(args.model_config.pretrained_qwen_model_path)
        pretrained_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_config.pretrained_qwen_model_path)
        pretrained_model2 = Qwen2_5_VLModel.from_pretrained(args.model_config.pretrained_qwen_model_path)
        lvlm_model.model = pretrained_model2
        lvlm_model.visual = pretrained_model.visual
        lvlm_model.lm_head = pretrained_model.lm_head

    denoiser_cfg = args.model_config.denoiser_config
    _denoiser_type = args.model_config.denoiser_type
    accelerator.print(f"🔧 检查 Z-Image 权重修复: denoiser_type={_denoiser_type}, denoiser_cfg type={type(denoiser_cfg)}")
    if _denoiser_type == "zimage" and denoiser_cfg is not None:
        if not isinstance(denoiser_cfg, dict):
            try:
                denoiser_cfg_dict = OmegaConf.to_container(denoiser_cfg, resolve=True)
            except Exception:
                denoiser_cfg_dict = dict(denoiser_cfg)
        else:
            denoiser_cfg_dict = denoiser_cfg
        zimage_path = denoiser_cfg_dict.get("zimage_path") if isinstance(denoiser_cfg_dict, dict) else None
        if zimage_path:
            import os as _os
            _transformer_path = _os.path.join(zimage_path, "transformer")
            if _os.path.exists(_transformer_path):
                from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
                accelerator.print(f"🔧 修复: 从预训练路径重新加载 Z-Image transformer 权重: {_transformer_path}")
                _pretrained_transformer = ZImageTransformer2DModel.from_pretrained(
                    _transformer_path,
                    torch_dtype=torch.bfloat16,
                )
                msg = lvlm_model.denoise_tower.denoiser.load_state_dict(
                    _pretrained_transformer.state_dict(), strict=True
                )
                accelerator.print(f"🔧 修复: Z-Image transformer 权重重新加载完成")
                accelerator.print(f"   missing_keys: {len(msg.missing_keys)}, unexpected_keys: {len(msg.unexpected_keys)}")
                if len(msg.missing_keys) > 0:
                    accelerator.print(f"   ⚠️ missing_keys: {msg.missing_keys[:10]}...")
                if len(msg.unexpected_keys) > 0:
                    accelerator.print(f"   ⚠️ unexpected_keys: {msg.unexpected_keys[:10]}...")
                del _pretrained_transformer
                import gc
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                accelerator.print(f"✅ Z-Image transformer 权重已修复，确保与预训练模型完全一致")
            else:
                accelerator.print(f"⚠️ Z-Image transformer 路径不存在: {_transformer_path}")

    _zimage_lora_path = getattr(args.model_config, 'zimage_lora_path', None)
    if _denoiser_type == "zimage" and _zimage_lora_path is not None:
        import os as _os
        if _os.path.exists(_zimage_lora_path):
            from peft import PeftModel as _EvalPeftModel, LoraConfig as _EvalLoraConfig
            if not isinstance(lvlm_model.denoise_tower.denoiser, _EvalPeftModel):
                accelerator.print(f"🔧 加载 Z-Image LoRA 权重: {_zimage_lora_path}")
                lvlm_model.denoise_tower.denoiser = _EvalPeftModel.from_pretrained(
                    lvlm_model.denoise_tower.denoiser,
                    _zimage_lora_path,
                )
                accelerator.print(f"✅ Z-Image LoRA 加载成功")
                accelerator.print(f"🔧 合并 LoRA 到基础权重...")
                lvlm_model.denoise_tower.denoiser = lvlm_model.denoise_tower.denoiser.merge_and_unload()
                accelerator.print(f"✅ Z-Image LoRA 已合并")
            else:
                accelerator.print("ℹ️  Z-Image denoiser 已是 PeftModel，跳过 LoRA 加载")
        else:
            accelerator.print(f"⚠️ zimage_lora_path 不存在: {_zimage_lora_path}")

    lvlm_tokenizer, image_processor, processor = None, None, None
    if dataset_type == "qwen2vl" or dataset_type == "qwen2p5vl":
        processor = AutoProcessor.from_pretrained(
            args.model_config.pretrained_lvlm_name_or_path,
        )
        lvlm_tokenizer = processor.tokenizer
        image_processor = processor.image_processor

    elif dataset_type == "llava":
        lvlm_tokenizer = AutoTokenizer.from_pretrained(
            args.model_config.pretrained_lvlm_name_or_path,
        )
        image_processor = AutoImageProcessor.from_pretrained(
            args.model_config.pretrained_lvlm_name_or_path,
        )
    else:
        raise NotImplementedError(
            f"Only support dataset_type in ['qwen2vl', 'llava'], but found {dataset_type}"
        )

    siglip_processor, siglip_model = None, None
    if args.model_config.pretrained_siglip_name_or_path is not None:
        from transformers import SiglipImageProcessor, SiglipVisionModel

        siglip_processor = SiglipImageProcessor.from_pretrained(
            args.model_config.pretrained_siglip_name_or_path
        )
        siglip_model = SiglipVisionModel.from_pretrained(
            args.model_config.pretrained_siglip_name_or_path,
            attn_implementation=attn_implementation,
        )
        accelerator.print(f"\nSiglipVisionModel结构：{siglip_model}")

    denoiser_type = getattr(args.model_config, 'denoiser_type', None) or "flux"

    if denoiser_type == "zimage":
        tokenizer_one = AutoTokenizer.from_pretrained(
            args.model_config.pretrained_denoiser_name_or_path,
            subfolder="tokenizer",
            trust_remote_code=True,
        )
        try:
            from transformers import AutoConfig, AutoModel
            config = AutoConfig.from_pretrained(
                args.model_config.pretrained_denoiser_name_or_path,
                subfolder="text_encoder",
                trust_remote_code=True,
            )
            text_encoder_cls_one = AutoModel.from_pretrained(
                args.model_config.pretrained_denoiser_name_or_path,
                subfolder="text_encoder",
                config=config,
                trust_remote_code=True,
                torch_dtype=weight_dtype,
            )
        except Exception as e:
            accelerator.print(f"⚠️  Z-Image text_encoder 加载失败: {e}")
            text_encoder_cls_one = None
        tokenizer_two = None
        text_encoder_cls_two = None
    else:
        tokenizer_one = CLIPTokenizer.from_pretrained(
            args.model_config.pretrained_denoiser_name_or_path,
            subfolder="tokenizer",
        )
        tokenizer_two = T5TokenizerFast.from_pretrained(
            args.model_config.pretrained_denoiser_name_or_path,
            subfolder="tokenizer_2",
        )
        text_encoder_cls_one = CLIPTextModel.from_pretrained(
            args.model_config.pretrained_denoiser_name_or_path,
            subfolder="text_encoder",
        )
        text_encoder_cls_two = T5EncoderModel.from_pretrained(
            args.model_config.pretrained_denoiser_name_or_path,
            subfolder="text_encoder_2",
        )

    vae = AutoencoderKL.from_pretrained(
        args.model_config.pretrained_denoiser_name_or_path,
        subfolder="vae",
    )

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.model_config.pretrained_denoiser_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    vae_dtype = torch.float32 if args.model_config.vae_fp32 else weight_dtype
    vae.to(accelerator.device, dtype=vae_dtype)
    accelerator.print(
        f"\n\n\nLoad vae model finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
    )

    if text_encoder_cls_one is not None:
        text_encoder_cls_one.to(accelerator.device, dtype=weight_dtype)
        accelerator.print(
            f"\nLoad text_encoder_cls_one model finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
        )

    if text_encoder_cls_two is not None:
        text_encoder_cls_two.to(accelerator.device, dtype=weight_dtype)
        accelerator.print(
            f"\nLoad text_encoder_cls_two model finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
        )

    lvlm_model.to(accelerator.device, dtype=weight_dtype)
    accelerator.print(
        f"\nLoad lvlm_model finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
    )

    if siglip_model is not None:
        siglip_model.to(accelerator.device, dtype=weight_dtype)
        accelerator.print(
            f"Load siglip model finish, memory_allocated: {torch.cuda.memory_allocated()/GB:.2f} GB"
        )

    vae.requires_grad_(False)
    if text_encoder_cls_one is not None:
        text_encoder_cls_one.requires_grad_(False)
    if text_encoder_cls_two is not None:
        text_encoder_cls_two.requires_grad_(False)
    lvlm_model.requires_grad_(False)
    lvlm_model.denoise_tower.requires_grad_(False)
    if siglip_model is not None:
        siglip_model.requires_grad_(False)

    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            for i, model in enumerate(models):
                if isinstance(accelerator.unwrap_model(model), model_class):
                    accelerator.unwrap_model(model).save_pretrained(
                        os.path.join(output_dir, "univa"),
                    )
                    processor.save_pretrained(
                        os.path.join(output_dir, "univa"),
                    )
                else:
                    raise ValueError(f"Wrong model supplied: {type(model)=}.")
                if weights:
                    weights.pop()
        if args.training_config.ema_deepspeed_config_file is not None:
            ema_model.save_pretrained(os.path.join(output_dir, "model_ema"))
            if accelerator.is_main_process:
                processor.save_pretrained(os.path.join(output_dir, "model_ema"))

    def load_model_hook(models, input_dir):
        for _ in range(len(models)):
            model = models.pop()

            if isinstance(accelerator.unwrap_model(model), model_class) or isinstance(accelerator.unwrap_model(model), PeftModel):
                load_model = model_class.from_pretrained(
                    input_dir, subfolder="univa",
                    attn_implementation=attn_implementation,
                )
                model.load_state_dict(load_model.state_dict())
                del load_model
            else:
                raise ValueError(f"Unsupported model found: {type(model)=}")

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    for name, param in lvlm_model.named_parameters():
        if "denoise_tower.denoise_projector" in name:
            param.requires_grad_(False)
        if "denoise_tower.vae_projector" in name:
            param.requires_grad_(False)
        if "denoise_tower.siglip_projector" in name:
            param.requires_grad_(False)

    if args.model_config.pretrained_mlp2_path is not None:
        pretrained_mlp2 = torch.load(args.model_config.pretrained_mlp2_path)
        if accelerator.is_main_process:
            accelerator.print(
                f"Load {[k for k in pretrained_mlp2.keys()]} from {args.model_config.pretrained_mlp2_path}"
            )
        msg = lvlm_model.load_state_dict(pretrained_mlp2, strict=False)
        assert len(msg[1]) == 0, msg

    if args.model_config.pretrained_mlp3_path is not None:
        pretrained_mlp3 = torch.load(args.model_config.pretrained_mlp3_path)
        if accelerator.is_main_process:
            accelerator.print(
                f"Load {[k for k in pretrained_mlp3.keys()]} from {args.model_config.pretrained_mlp3_path}"
            )
        msg = lvlm_model.load_state_dict(pretrained_mlp3, strict=False)
        assert len(msg[1]) == 0, msg

    if args.model_config.pretrained_siglip_mlp_path is not None:
        pretrained_siglip_mlp = torch.load(args.model_config.pretrained_siglip_mlp_path)
        if accelerator.is_main_process:
            accelerator.print(
                f"Load {[k for k in pretrained_siglip_mlp.keys()]} from {args.model_config.pretrained_siglip_mlp_path}"
            )
        msg = lvlm_model.load_state_dict(pretrained_siglip_mlp, strict=False)
        assert len(msg[1]) == 0, msg

    prompter = PROMPT_TYPE[dataset_type]()
    anchor_pixels = args.dataset_config.height * args.dataset_config.width
    resize_lambda = transforms.Lambda(
        lambda img: transforms.Resize(
            dynamic_resize(
                img.shape[1], img.shape[2], args.dataset_config.anyres, anchor_pixels
            ),
            interpolation=transforms.InterpolationMode.BICUBIC,
        )(img)
    )
    transform = transforms.Compose(
        [
            resize_lambda,
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    data_collator = DataCollator(
        tokenizer=lvlm_tokenizer, padding_side=args.dataset_config.padding_side
    )
    dataset = dataset_class(
        dataset_type=dataset_type,
        data_txt=args.dataset_config.data_txt,
        transform=transform,
        tokenizer=lvlm_tokenizer,
        prompter=prompter,
        image_processor=image_processor,
        processor=processor,
        min_pixels=args.dataset_config.min_pixels,
        max_pixels=args.dataset_config.max_pixels,
        image_token_length=lvlm_model.config.image_token_length,
        only_generated_task=True,
        drop_prompt_rate=args.training_config.drop_condition_rate,
        joint_ref_feature=args.model_config.joint_ref_feature,
        anyres=args.dataset_config.anyres,
        mask_weight_type=args.training_config.mask_weight_type,
        siglip_processor=siglip_processor,
        ocr_enhancer=args.dataset_config.ocr_enhancer,
        random_data=args.dataset_config.random_data,
    )
    lvlm_model.config.image_token_id = dataset.image_token_id
    lvlm_model.config.image_begin_token_id = dataset.image_begin_token_id
    lvlm_model.config.image_end_token_id = dataset.image_end_token_id

    val_dataloader = DataLoader(
        dataset=dataset,
        batch_size=args.dataset_config.batch_size,
        shuffle=False,
        pin_memory=args.dataset_config.pin_memory,
        num_workers=args.dataset_config.num_workers,
        collate_fn=data_collator,
        prefetch_factor=None if args.dataset_config.num_workers == 0 else 4,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    if denoiser_type == "zimage":
        tokenizers = None
        text_encoders = None
        empty_t5_prompt_embeds = None
        empty_pooled_prompt_embeds = None
    else:
        tokenizers = [tokenizer_one, tokenizer_two]
        text_encoders = [
            text_encoder_cls_one,
            text_encoder_cls_two,
        ]
        empty_t5_prompt_embeds, empty_pooled_prompt_embeds = encode_prompt(
            text_encoders,
            tokenizers,
            prompt="",
            max_sequence_length=256,
            device=accelerator.device,
            num_images_per_prompt=1,
        )
        empty_pooled_prompt_embeds = empty_pooled_prompt_embeds.repeat(
            args.dataset_config.batch_size, 1
        )

        if args.training_config.drop_t5_rate == 1.0:
            del text_encoders, text_encoder_cls_one, text_encoder_cls_two
            free_memory()

    for _eval_epoch in range(1):
        if True:

            validation_data_iter = iter(val_dataloader)
            generated_text_list = []
            images_list = []
            siglip_img_list = []
            pred_parsed_list = []
            ocr_img_list = []
            base_eval_prompts = []
            base_eval_image_paths = []
            base_gt_image_paths = []
            base_phase_names = []
            base_gt_title = []
            base_eval_image_max_ratio = []
            max_eval_samples = getattr(args.training_config, 'max_eval_samples', None)
            for i in range(len(val_dataloader)):
                batch_val = next(validation_data_iter)
                for j in range(len(batch_val['origin_prompt'])):
                    base_eval_prompts.append(batch_val['origin_prompt'][j])
                    base_eval_image_paths.append(batch_val['image_paths'][j][0])
                    base_gt_image_paths.append(batch_val['image_paths'][j][-1])
                    base_phase_names.append("vlm->text and image")
                    base_gt_title.append(batch_val['gt_title'][j])
                    if max_eval_samples and len(base_eval_prompts) >= max_eval_samples:
                        break
                if max_eval_samples and len(base_eval_prompts) >= max_eval_samples:
                    break
            if max_eval_samples:
                pass

            if True:
                if len(base_eval_prompts) > 0:
                    unwrapped_lvlm_model = accelerator.unwrap_model(lvlm_model)
                    if denoiser_type == "zimage":
                        from diffusers import ZImageImg2ImgPipeline
                        pipe = ZImageImg2ImgPipeline(
                            transformer=unwrapped_lvlm_model.denoise_tower.denoiser,
                            vae=vae,
                            scheduler=noise_scheduler_copy,
                            text_encoder=text_encoder_cls_one,
                            tokenizer=tokenizer_one,
                        )
                        pipe.to(accelerator.device)
                        accelerator.print("✅ Z-Image evaluation pipeline 创建成功")
                    else:
                        pipe = FluxPipeline.from_pretrained(
                            args.model_config.pretrained_denoiser_name_or_path,
                            torch_dtype=weight_dtype,
                        )
                        if args.model_config.flux_lora_path:
                            pipe.load_lora_weights(args.model_config.flux_lora_path)
                            pipe.fuse_lora(lora_scale=1.0)
                            pipe.unload_lora_weights()
                        pipe.to(accelerator.device)
                        pipe.text_encoder=None
                        pipe.text_encoder2=None

                def warpped_log_validation(
                    prompt,
                    image_path,
                    text_encoders,
                    phase_name,
                    only_use_t5,
                    joint_ref_feature,
                    joint_ref_feature_as_condition,
                ):

                    generated_text, images, siglip_img, pred_parsed, ocr_img = log_validation(
                        accelerator=accelerator,
                        prompt=prompt,
                        image_path=image_path,
                        image_processor=image_processor,
                        args=args,
                        vae=vae,
                        lvlm_model=lvlm_model,
                        tokenizer=lvlm_tokenizer,
                        prompter=prompter,
                        pooled_prompt_embeds=empty_pooled_prompt_embeds,
                        negative_pooled_prompt_embeds=empty_pooled_prompt_embeds,
                        weight_dtype=weight_dtype,
                        processor=processor,
                        min_pixels=args.dataset_config.min_pixels,
                        max_pixels=args.dataset_config.max_pixels,
                        dataset_type=dataset_type,
                        _process_image_token=dataset_class._process_image_token,
                        _load_image=dataset_class._load_image,
                        text_encoders=text_encoders,
                        tokenizers=tokenizers,
                        negative_t5_prompt_embeds=empty_t5_prompt_embeds,
                        vae_image_transform=transform,
                        anyres=args.dataset_config.anyres,
                        phase_name=phase_name,
                        only_use_t5=only_use_t5,
                        joint_ref_feature=joint_ref_feature,
                        joint_ref_feature_as_condition=joint_ref_feature_as_condition,
                        siglip_processor=siglip_processor,
                        siglip_model=siglip_model,
                        pipe=pipe,
                        unwrapped_lvlm_model=unwrapped_lvlm_model,
                        denoiser_type=denoiser_type,
                    )

                    return generated_text, images, siglip_img, pred_parsed, ocr_img

                if len(base_eval_prompts) > 0:
                    eval_save_dir = args.training_config.output_dir
                    pred_dir = os.path.join(eval_save_dir, "predicted_images")
                    gt_dir = os.path.join(eval_save_dir, "ground_truth_images")
                    concat_dir = os.path.join(eval_save_dir, "concat_images")
                    for d in [pred_dir, gt_dir, concat_dir]:
                        os.makedirs(d, exist_ok=True)

                    total = len(base_eval_prompts)
                    eval_pbar = tqdm(
                        zip(base_eval_prompts, base_eval_image_paths, base_gt_image_paths, base_phase_names),
                        total=total,
                        desc="\033[36m🖼  Z-Image Eval\033[0m",
                        bar_format="{l_bar}\033[32m{bar}\033[0m| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
                        ncols=90,
                    )
                    for sample_idx, (prompt_i, img_path_i, gt_path_i, phase_i) in enumerate(eval_pbar):
                        if args.model_config.only_use_t5:
                            generated_text, images, siglip_img, pred_parsed, ocr_img = warpped_log_validation(
                                prompt=prompt_i,
                                image_path=img_path_i,
                                text_encoders=[None, text_encoders[1]],
                                phase_name=phase_i.replace("vlm", "t5"),
                                only_use_t5=True,
                                joint_ref_feature=False,
                                joint_ref_feature_as_condition=False,
                            )
                        else:
                            generated_text, images, siglip_img, pred_parsed, ocr_img = warpped_log_validation(
                                prompt=prompt_i,
                                image_path=img_path_i,
                                text_encoders=(
                                    [None, text_encoders[1]]
                                    if args.training_config.drop_t5_rate < 1.0
                                    else None
                                ),
                                phase_name=(
                                    ("t5-" + phase_i)
                                    if args.training_config.drop_t5_rate < 1.0
                                    else phase_i
                                ),
                                only_use_t5=False,
                                joint_ref_feature=False,
                                joint_ref_feature_as_condition=False,
                            )
                        generated_text_list.append(generated_text)
                        images_list.append(images)

                        pred_img = images[0] if images and len(images) > 0 else Image.new('RGB', (args.dataset_config.width, args.dataset_config.height), (0,0,0))
                        pred_img.save(os.path.join(pred_dir, f"{sample_idx:04d}.png"))

                        try:
                            gt_img = Image.open(gt_path_i).convert('RGB').resize(pred_img.size)
                        except Exception:
                            gt_img = Image.new('RGB', pred_img.size, (128, 128, 128))
                        gt_img.save(os.path.join(gt_dir, f"{sample_idx:04d}.png"))

                        try:
                            cond_path = img_path_i[0] if isinstance(img_path_i, (list, tuple)) else img_path_i
                            cond_img = Image.open(cond_path).convert('RGB').resize(pred_img.size)
                        except Exception:
                            cond_img = Image.new('RGB', pred_img.size, (0, 0, 0))

                        concat_w = pred_img.size[0] * 3
                        concat_h = pred_img.size[1]
                        concat_img = Image.new('RGB', (concat_w, concat_h))
                        concat_img.paste(cond_img, (0, 0))
                        concat_img.paste(pred_img, (pred_img.size[0], 0))
                        concat_img.paste(gt_img, (pred_img.size[0] * 2, 0))
                        concat_img.save(os.path.join(concat_dir, f"{sample_idx:04d}.png"))

                        eval_pbar.set_postfix_str(f"saved {sample_idx:04d}.png")

            text_result = []
            json_path = os.path.join(args.training_config.output_dir, "titles_comparison.json")
            for j in range(len(generated_text_list)):
                titles_data = {
                    "pred_title": generated_text_list[j],
                    "gt_title": base_gt_title[j],
                }
                text_result.append(titles_data)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(text_result, f, ensure_ascii=False, indent=2)

            if len(base_eval_prompts) > 0:
                del pipe
                free_memory()


def save_validation_results(
    pred_titles: List[str],
    pred_images: List,
    gt_titles: List[str],
    gt_images: List[str],
    trans_images: List[str],
    siglip_images: List,
    pred_parsed_list: dict,
    ocr_img_list: List,
    save_path: str,
    max_ratio,
    start_index: int = 0,
    save_json: bool = True,
    combined_img_filename: str = "comparison_grid.png",
):

    os.makedirs(save_path, exist_ok=True)

    json_path = os.path.join(save_path, "titles_comparison.json")
    if save_json:
        titles_data = {
            "predictions": pred_titles,
            "ground_truth": gt_titles,
            "count": len(pred_titles)
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(titles_data, f, ensure_ascii=False, indent=2)

    pred_dir = os.path.join(save_path, "predicted_images")
    trans_dir = os.path.join(save_path, "transformed_images")
    gt_dir = os.path.join(save_path, "ground_truth_images")
    siglip_dir = os.path.join(save_path, "siglip_images")
    ocr_dir = os.path.join(save_path, "ocr_images")
    combined_dir = os.path.join(save_path, "combined_comparison")

    for dir_path in [pred_dir, trans_dir, gt_dir, combined_dir, siglip_dir, ocr_dir]:
        os.makedirs(dir_path, exist_ok=True)

    num_images = len(pred_images)
    target_size = (384, 384)

    resized_pred_images = []
    resized_trans_images = []
    resized_gt_images = []
    resized_siglip_images_for_grid = []
    resized_ocr_images_for_grid = []

    def draw_layout_on_image(image, layout, color="red", width=5):
        if image is None:
            return None
        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)

        boxes_to_draw = []
        if layout:
            if isinstance(layout[0], (int, float)):
                if len(layout) == 4:
                    boxes_to_draw.append(layout)
            elif isinstance(layout[0], (list, tuple)):
                boxes_to_draw.extend(layout)

        for box in boxes_to_draw:
            if not box or len(box) < 4:
                continue
            x1, y1, x2, y2 = box

            if x1 > x2 or y1 > y2:
                print(f"Warning: Found invalid layout {box}, skipping...")
                continue

            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        return img_draw

    for i, pred_img in enumerate(pred_images):
        idx = i + start_index
        resized_pred = pred_img[0].resize(target_size)
        resized_pred.save(os.path.join(pred_dir, f"pred_{idx:04d}.png"))
        resized_pred_images.append(resized_pred)

    for i, ocr_img in enumerate(ocr_img_list):
        idx = i + start_index
        if ocr_img is not None:
            resized_ocr = ocr_img.resize(target_size)
            resized_ocr.save(os.path.join(ocr_dir, f"ocr_{idx:04d}.png"))

            layout = pred_parsed_list[i].get("text_layout", []) if i < len(pred_parsed_list) else []
            img_with_box = draw_layout_on_image(ocr_img, layout, color="red")
            resized_ocr_box = img_with_box.resize(target_size)
            resized_ocr_images_for_grid.append(resized_ocr_box)
        else:
            blank_img = Image.new('RGB', target_size, (128, 128, 128))
            blank_img.save(os.path.join(ocr_dir, f"ocr_{idx:04d}.png"))
            resized_ocr_images_for_grid.append(blank_img)

    for i, siglip_img in enumerate(siglip_images):
        idx = i + start_index
        if siglip_img is not None:
             resized_siglip = siglip_img.resize(target_size)
             resized_siglip.save(os.path.join(siglip_dir, f"siglip_{idx:04d}.png"))

             layout = pred_parsed_list[i].get("obj_layout", []) if i < len(pred_parsed_list) else []
             img_with_box = draw_layout_on_image(siglip_img, layout, color="green")
             resized_siglip_box = img_with_box.resize(target_size)
             resized_siglip_images_for_grid.append(resized_siglip_box)
        else:
             blank_img = Image.new('RGB', target_size, (128, 128, 128))
             blank_img.save(os.path.join(siglip_dir, f"siglip_{idx:04d}.png"))
             resized_siglip_images_for_grid.append(blank_img)

    for i, trans_item in enumerate(trans_images):
        idx = i + start_index
        if isinstance(trans_item, str) and os.path.exists(trans_item):
            trans_img = transparent_to_white(trans_item, no_text=False).resize(target_size)
            trans_img.save(os.path.join(trans_dir, f"trans_{idx:04d}.png"))
            resized_trans_images.append(trans_img)
        elif isinstance(trans_item, Image.Image):
            trans_img = trans_item.resize(target_size)
            trans_img.save(os.path.join(trans_dir, f"trans_{idx:04d}.png"))
            resized_trans_images.append(trans_img)
        else:
            blank_img = Image.new('RGB', target_size, (128, 128, 128))
            blank_img.save(os.path.join(trans_dir, f"trans_{idx:04d}.png"))
            resized_trans_images.append(blank_img)

    for i, gt_item in enumerate(gt_images):
        idx = i + start_index
        if isinstance(gt_item, str):
            if os.path.exists(gt_item):
                gt_img = transparent_to_white(gt_item, no_text=False).resize(target_size)
                gt_img.save(os.path.join(gt_dir, f"gt_{idx:04d}.png"))
                resized_gt_images.append(gt_img)
            else:
                blank_img = Image.new('RGB', target_size, (128, 128, 128))
                blank_img.save(os.path.join(gt_dir, f"gt_{idx:04d}.png"))
                resized_gt_images.append(blank_img)
        elif isinstance(gt_item, Image.Image):
            gt_img = gt_item.resize(target_size)
            gt_img.save(os.path.join(gt_dir, f"gt_{idx:04d}.png"))
            resized_gt_images.append(gt_img)
        else:
            blank_img = Image.new('RGB', target_size, (128, 128, 128))
            blank_img.save(os.path.join(gt_dir, f"gt_{idx:04d}.png"))
            resized_gt_images.append(blank_img)

    if num_images > 0:
        img_width, img_height = target_size

        combined_width = img_width * num_images
        combined_height = img_height * 5
        combined_img = Image.new('RGB', (combined_width, combined_height), (255, 255, 255))

        for i in range(num_images):
            combined_img.paste(resized_pred_images[i], (i * img_width, 0))

            if i < len(resized_ocr_images_for_grid):
                combined_img.paste(resized_ocr_images_for_grid[i], (i * img_width, img_height))

            if i < len(resized_siglip_images_for_grid):
                combined_img.paste(resized_siglip_images_for_grid[i], (i * img_width, img_height * 2))

            if i < len(resized_trans_images):
                combined_img.paste(resized_trans_images[i], (i * img_width, img_height * 3))

            if i < len(resized_gt_images):
                combined_img.paste(resized_gt_images[i], (i * img_width, img_height * 4))

        combined_img.save(os.path.join(combined_dir, combined_img_filename))

    print(f"验证结果已保存到: {save_path}")
    if save_json:
        print(f"- 标题对比: {json_path}")
    print(f"- 预测图片: {pred_dir}")
    print(f"- OCR图片: {ocr_dir}")
    print(f"- SigLIP图片: {siglip_dir}")
    print(f"- 转换图片: {trans_dir}")
    print(f"- 真实图片: {gt_dir}")
    print(f"- 对比大图: {combined_dir}/{combined_img_filename}")


def move_product_to_position(target_coords, image):

    if len(target_coords) < 4:
        return image

    img_np = np.array(image)

    threshold = 10
    if len(img_np.shape) == 3:
        mask = np.any(img_np > threshold, axis=2)
    else:
        mask = img_np > threshold

    coords = np.argwhere(mask)

    if coords.size == 0:
        return image

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    product = image.crop((x_min, y_min, x_max + 1, y_max + 1))

    tgt_x1, tgt_y1, tgt_x2, tgt_y2 = target_coords
    tgt_w = int(tgt_x2 - tgt_x1)
    tgt_h = int(tgt_y2 - tgt_y1)

    if tgt_w <= 0 or tgt_h <= 0:
        return image

    prod_w, prod_h = product.size

    is_prod_horizontal = prod_w > prod_h
    is_tgt_horizontal = tgt_w > tgt_h

    if is_prod_horizontal != is_tgt_horizontal:
        min_side = min(tgt_w, tgt_h)
        scale = min_side / max(prod_w, prod_h)
    else:
        scale_w = tgt_w / prod_w
        scale_h = tgt_h / prod_h
        scale = min(scale_w, scale_h)

    new_w = int(prod_w * scale)
    new_h = int(prod_h * scale)
    product = product.resize((new_w, new_h), Image.Resampling.LANCZOS)
    prod_w, prod_h = product.size

    paste_x = int(tgt_x1 + (tgt_w - prod_w) / 2)
    paste_y = int(tgt_y1 + (tgt_h - prod_h) / 2)

    new_image = Image.new("RGB", image.size, (0, 0, 0))
    new_image.paste(product, (paste_x, paste_y))

    return new_image


def parse_structured_response(response):
    result = {
        "title": "",
        "obj_layout": [],
        "text_layout": [],
        "text_content": []
    }

    try:
        title_match = re.search(r'<title>(.*?)</title>', response, re.DOTALL)
        if title_match:
            result["title"] = title_match.group(1).strip()

        layout_match = re.search(r'<layout>(.*?)</layout>', response, re.DOTALL)
        if layout_match:
            layout_content = layout_match.group(1)

            product_matches = re.findall(r'<(?:product|obj)>(.*?)</(?:product|obj)>', layout_content)
            for prod_match in product_matches:
                try:
                    clean_coords = prod_match.replace('[', '').replace(']', '')
                    coords = [float(x.strip()) for x in clean_coords.split(',')]
                    if len(coords) == 4:
                        result["obj_layout"].append(coords)
                except (ValueError, IndexError):
                    continue

            text_matches = re.findall(r'<text>(.*?)</text>', layout_content, re.DOTALL)
            for text_match in text_matches:
                try:
                    coords = []
                    content = ""

                    match_with_bracket = re.match(r'^\s*\[(.*?)\](.*)$', text_match, re.DOTALL)

                    if match_with_bracket:
                        coords_str = match_with_bracket.group(1)
                        content = match_with_bracket.group(2).strip()
                        coords = [float(x.strip()) for x in coords_str.split(',')]
                    else:
                        clean_coords = text_match.replace('[', '').replace(']', '')
                        parts = clean_coords.split(',')
                        if len(parts) >= 4 and all(p.strip().replace('.','',1).isdigit() for p in parts[:4]):
                            coords = [float(x.strip()) for x in parts[:4]]
                            content = ""

                    if len(coords) == 4:
                        result["text_layout"].append(coords)
                        result["text_content"].append(content)

                except (ValueError, IndexError):
                    continue

    except Exception as e:
        print(f"Warning: Error parsing structured response: {e}")
        result["title"] = response.strip()

    return result


def generate_conversation(
    accelerator: Accelerator,
    prompt: str,
    args: UnivaTrainingDenoiseConfig,
    tokenizer: PreTrainedTokenizer,
    prompter: Qwen2Prompter,
    dataset_type: str = "llava",
    _process_image_token: Optional[Callable] = None,
    ocr_sentences: str = "",
    Qwen_title: str = "",
    image_token_lengths: int = 0,
    denoiser_type: str = "flux",
    ):
    image_token = SPACIAL_TOKEN[dataset_type]["image_token"]
    image_begin_token = SPACIAL_TOKEN[dataset_type]["image_begin_token"]
    image_end_token = SPACIAL_TOKEN[dataset_type]["image_end_token"]

    prompt = prompt.replace("<image>", image_token)

    test_prompt = [
        {"from": "user", "value": prompt + ocr_sentences},
        {"from": "assistant", "value": Qwen_title + image_begin_token}
    ]
    prompt = prompter.image_inference_template(test_prompt)

    if denoiser_type == "zimage":
        negative_prompt_text = " "
    else:
        _neg_conv = [
            {"from": "user", "value": "Generate a title and an image."},
            {"from": "assistant", "value": image_begin_token}
        ]
        negative_prompt_text = prompter.image_inference_template(_neg_conv)

    print('*'*50)
    print('prompt for image:')
    print(prompt)
    print(negative_prompt_text)

    input_ids = tokenizer.batch_encode_plus(
        [prompt, negative_prompt_text],
        padding="longest",
        return_tensors="pt",
        padding_side=args.dataset_config.padding_side,
    ).input_ids.to(accelerator.device)

    prompt_input_ids = input_ids[0].unsqueeze(0)
    prompt_input_ids, _, image_position = _process_image_token(
        prompt_input_ids,
        image_token_id=tokenizer.convert_tokens_to_ids(image_token),
        image_begin_token_id=tokenizer.convert_tokens_to_ids(image_begin_token),
        image_end_token_id=tokenizer.convert_tokens_to_ids(image_end_token),
        image_token_lengths=image_token_lengths,
    )

    neg_input_ids = input_ids[1].unsqueeze(0)
    neg_input_ids, _, _ = _process_image_token(
        neg_input_ids,
        image_token_id=tokenizer.convert_tokens_to_ids(image_token),
        image_begin_token_id=tokenizer.convert_tokens_to_ids(image_begin_token),
        image_end_token_id=tokenizer.convert_tokens_to_ids(image_end_token),
        image_token_lengths=image_token_lengths,
    )

    input_ids = torch.nn.utils.rnn.pad_sequence(
        [prompt_input_ids[0], neg_input_ids[0]],
        padding_value=tokenizer.pad_token_id,
        batch_first=True,
        padding_side=args.dataset_config.padding_side,
    )
    return input_ids, image_position


@torch.no_grad()
def log_validation(
    accelerator: Accelerator,
    prompt: str,
    args: UnivaTrainingDenoiseConfig,
    vae: AutoencoderKL,
    lvlm_model: UnivaQwen2ForCausalLM,
    tokenizer: PreTrainedTokenizer,
    prompter: Qwen2Prompter,
    weight_dtype: torch.dtype,
    negative_t5_prompt_embeds: Optional[torch.Tensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.Tensor] = None,
    image_path: Optional[str] = None,
    image_processor: Optional[Callable] = None,
    processor: Optional[Callable] = None,
    max_pixels: int = 384 * 384,
    min_pixels: int = 384 * 384,
    dataset_type: str = "llava",
    _process_image_token: Optional[Callable] = None,
    _load_image: Optional[Callable] = None,
    pooled_prompt_embeds: Optional[torch.Tensor] = None,
    text_encoders=None,
    tokenizers=None,
    joint_ref_feature: bool = False,
    joint_ref_feature_as_condition: bool = False,
    vae_image_transform: Optional[Callable] = None,
    ref_cfg: bool = True,
    anyres: bool = False,
    phase_name: Optional[str] = None,
    only_use_t5: bool = False,
    siglip_model: Optional[Callable] = None,
    siglip_processor: Optional[Callable] = None,
    pipe: Optional[Callable] = None,
    unwrapped_lvlm_model: Optional[Callable] = None,
    denoiser_type: str = "flux",
):

    image_token = SPACIAL_TOKEN[dataset_type]["image_token"]
    image_begin_token = SPACIAL_TOKEN[dataset_type]["image_begin_token"]
    image_end_token = SPACIAL_TOKEN[dataset_type]["image_end_token"]

    origin_prompt = deepcopy(prompt)

    prompt = prompt.replace("<image>", image_token)
    num_images = prompt.count(image_token)

    if image_path:
        assert (
            image_processor is not None or processor is not None
        ), "image_processor or processor must be provided if image_path is provided"
        assert (
            image_token in prompt
        ), f"prompt must have {image_token} if image_path is provided"

    if text_encoders is not None and tokenizers is not None:
        t5_prompt = prompt.replace(image_token, "").replace(
            "\n", ""
        )
        t5_prompt_embeds, _ = encode_prompt(
            text_encoders,
            tokenizers,
            prompt=t5_prompt,
            max_sequence_length=256,
            device=accelerator.device,
            num_images_per_prompt=1,
        )
    else:
        assert not only_use_t5
        t5_prompt_embeds = None

    ocr_sentences = ""
    cur_i = 0
    if args.dataset_config.ocr_enhancer:
        image_path = [image_path] if isinstance(image_path, str) else image_path
        num_img = prompt.count(image_token)
        ocr_sentences = []
        for i in range(num_img):
            ocr_sentences.append(get_ocr_result(image_path[cur_i], cur_i))
            cur_i += 1
        ocr_sentences = "\n".join(ocr_sentences)
    test_prompt = [
        {"from": "user", "value": prompt + ocr_sentences},
    ]
    prompt = prompter(test_prompt)

    if denoiser_type == "zimage":
        negative_prompt_init = " "
    else:
        _neg_conv = [
            {"from": "user", "value": "Generate an image."},
        ]
        negative_prompt_init = prompter(_neg_conv)

    input_ids = tokenizer.batch_encode_plus(
        [prompt, negative_prompt_init],
        padding="longest",
        return_tensors="pt",
        padding_side=args.dataset_config.padding_side,
    ).input_ids.to(accelerator.device)

    width, height = None, None
    siglip_hidden_states = None
    if image_path:
        image_path = [image_path] if isinstance(image_path, str) else image_path
        image_dict = _load_image(
            image_path,
            max_pixels=max_pixels,
            min_pixels=min_pixels,
            processor=processor,
            image_processor=image_processor,
            image_token=image_token,
            factor=1,
            last_image=image_path[-1],
            vae_image_transform=vae_image_transform,
            siglip_processor=siglip_processor,
        )
        image_token_lengths = image_dict["image_token_lengths"]
        pixel_values = image_dict["pixel_values"].cuda()
        image_grid_thw = image_dict["image_grid_thw"].cuda()
        ref_pixel_values = pad_list_of_tensors([image_dict["ref_pixel_values"]])
        if not isinstance(ref_pixel_values, list):
            ref_pixel_values = ref_pixel_values.cuda()
        pil_pixel_values = image_dict["pil_pixel_values"]
        if siglip_processor is not None:
            siglip_pixel_values = image_dict["siglip_pixel_values"].cuda()
            siglip_hidden_states = siglip_model(siglip_pixel_values).last_hidden_state

        prompt_input_ids = input_ids[0].unsqueeze(0)
        prompt_input_ids, _, image_position = _process_image_token(
            prompt_input_ids,
            image_token_id=tokenizer.convert_tokens_to_ids(image_token),
            image_begin_token_id=tokenizer.convert_tokens_to_ids(image_begin_token),
            image_end_token_id=tokenizer.convert_tokens_to_ids(image_end_token),
            image_token_lengths=image_token_lengths,
        )
        image_position = [image_position]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            [prompt_input_ids[0], input_ids[1]],
            padding_value=tokenizer.pad_token_id,
            batch_first=True,
            padding_side=args.dataset_config.padding_side,
        )

        width, height = Image.open(image_path[-1]).size
        anchor_pixels = args.dataset_config.width * args.dataset_config.height
        height, width = dynamic_resize(height, width, anyres, anchor_pixels)
    else:
        pixel_values = None
        image_position = None
        image_grid_thw = None
        ref_pixel_values = None
        height, width = args.dataset_config.height, args.dataset_config.width

    generator = (
        torch.Generator(device=accelerator.device).manual_seed(
            args.training_config.seed,
        )
        if args.training_config.seed is not None
        else None
    )
    latents, latent_image_ids = None, None
    latents_input_len = 0
    if joint_ref_feature or joint_ref_feature_as_condition:

        def prepare_latents(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            generator,
        ):
            from diffusers.utils.torch_utils import randn_tensor

            height = 2 * (int(height) // (pipe.vae_scale_factor * 2))
            width = 2 * (int(width) // (pipe.vae_scale_factor * 2))

            shape = (batch_size, num_channels_latents, height, width)

            if isinstance(generator, list) and len(generator) != batch_size:
                raise ValueError(
                    f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                    f" size of {batch_size}. Make sure the batch size matches the length of the generators."
                )

            latents = randn_tensor(
                shape, generator=generator, device=device, dtype=dtype
            )
            latents = FluxPipeline._pack_latents(
                latents, batch_size, num_channels_latents, height, width
            )

            return latents

        latents = prepare_latents(
            1,
            pipe.transformer.denoise_tower.denoiser.config.in_channels // 4,
            height or args.dataset_config.height,
            width or args.dataset_config.width,
            pipe.vae.dtype,
            pipe.vae.device,
            generator,
        )
        latents_input_len = latents.shape[-2]
        tmp_BS, tmp_mini_bs = ref_pixel_values.shape[:2]
        ref_pixel_values = rearrange(ref_pixel_values, "B b c h w -> (B b) c h w")
        assert tmp_BS == 1

        def encode_vae_and_pack(x_input):
            x_input = x_input.to(
                device=pipe.vae.device, dtype=pipe.vae.dtype, non_blocking=True
            )
            x = pipe.vae.encode(x_input).latent_dist.sample()
            x = (x - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
            x = x.to(dtype=weight_dtype)
            x_pack = FluxPipeline._pack_latents(
                x,
                batch_size=x.shape[0],
                num_channels_latents=x.shape[1],
                height=x.shape[2],
                width=x.shape[3],
            )
            return x, x_pack

        ref_features, ref_features_pack = encode_vae_and_pack(ref_pixel_values)
        ref_features_pack = rearrange(
            ref_features_pack, "(B b) n d -> B (b n) d", B=tmp_BS, b=tmp_mini_bs
        )
        latents = torch.cat([latents, ref_features_pack], dim=-2)
        latent_image_ids = FluxPipeline._prepare_latent_image_ids(
            tmp_BS,
            (height // pipe.vae_scale_factor // 2) * (1 + tmp_mini_bs),
            width // pipe.vae_scale_factor // 2,
            latents.device,
            latents.dtype,
        )

    if joint_ref_feature_as_condition:
        ref_features_for_vlm = F.avg_pool2d(ref_features, kernel_size=2, stride=2)
        ref_features_for_vlm = FluxPipeline._pack_latents(
            ref_features_for_vlm,
            batch_size=ref_features_for_vlm.shape[0],
            num_channels_latents=ref_features_for_vlm.shape[1],
            height=ref_features_for_vlm.shape[2],
            width=ref_features_for_vlm.shape[3],
        )
        ref_features_for_vlm = rearrange(
            ref_features_for_vlm, "(B b) n d -> B (b n) d", B=tmp_BS, b=tmp_mini_bs
        )
        assert tmp_BS == 1
        ref_features_for_vlm = ref_features_for_vlm.repeat(2, 1, 1)
    else:
        ref_features_for_vlm = None

    if not only_use_t5:
        unwrapped_lvlm_model.forward_denoiser = False
        unwrapped_lvlm_model.eval()
        accelerator.print("=== Qwen文本生成推理 ===")
        with torch.no_grad():
            attention_mask = input_ids.ne(tokenizer.pad_token_id)
            print(f"input_ids.shape: {input_ids.shape}")
            print(f"attention_mask.shape: {attention_mask.shape}")
            generated_ids = unwrapped_lvlm_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            input_token_len = input_ids.shape[1]
            generated_text = tokenizer.batch_decode(
                generated_ids[:, input_token_len:],
                skip_special_tokens=True
            )[0]

            accelerator.print(f"输入提示: {prompt}")
            accelerator.print(f"Qwen生成文本: {generated_text}")
            accelerator.print("=" * 50)

            pred_parsed = parse_qwen_output(generated_text)
            print("首次解析结果: ", pred_parsed)

            try:
                generated_text, reflection_history = reflection_and_correction_loop(
                    model=lvlm_model,
                    tokenizer=tokenizer,
                    initial_output=generated_text,
                    generation_instruction=prompt,
                    extra_source_context=None,
                    max_retries=2,
                    pass_score=80,
                    device=str(accelerator.device)
                )

                accelerator.print(f"反思后最终文本: {generated_text}")
                accelerator.print(f"反思历史轮数: {len(reflection_history)}")
                pred_parsed = parse_qwen_output(generated_text)
                accelerator.print(f"反思后解析结果: {pred_parsed}")

            except Exception as e:
                import traceback
                error_msg = traceback.format_exc()
                fallback_log = f"\n[Warning] 自我反思修正链路发生异常，已安全回退至原始生成的文本。\n详细报错信息:\n{error_msg}\n"

                if 'accelerator' in locals() and accelerator is not None:
                    accelerator.print(fallback_log)
                else:
                    print(fallback_log)

            if denoiser_type == "zimage":
                siglip_img = Image.open(image_path[0]) if isinstance(image_path, (list, tuple)) else Image.open(image_path)
                product_img = siglip_img.resize((width or args.dataset_config.width, height or args.dataset_config.height))
                ocr_img_origin = None
                ocr_img = None
                siglip_hidden_states_moved = None
            else:
                siglip_img = transparent_to_white(image_path[0], no_text=False)
                siglip_img = move_product_to_position(pred_parsed["obj_layout"][0], siglip_img)
                product_img = siglip_img.resize((width or args.dataset_config.width, height or args.dataset_config.height))
                print('+'*50)
                print('生成字形图')
                ocr_img_origin = visualize_ocr_results(pred_parsed, siglip_img.size[0], siglip_img.size[1])
                ocr_img = ocr_img_origin.resize((width or args.dataset_config.width, height or args.dataset_config.height))
                siglip_hidden_states_moved = None
                if siglip_processor is not None:
                    siglip_moved = siglip_processor.preprocess(images=(siglip_img), do_resize=True, return_tensors="pt", do_convert_rgb=True,).pixel_values
                    siglip_moved = siglip_moved.cuda()
                    siglip_hidden_states_moved = siglip_model(siglip_moved).last_hidden_state

            input_ids_lvlm, image_position_lvlm = generate_conversation(
                accelerator, origin_prompt, args, tokenizer,
                prompter, dataset_type, _process_image_token,
                ocr_sentences, generated_text, image_token_lengths,
                denoiser_type=denoiser_type,
            )

        accelerator.print(f"=== {denoiser_type.upper()} 图像生成推理 ===")
        attention_mask = input_ids_lvlm.ne(tokenizer.pad_token_id)
        print(f"new attention_mask: {attention_mask.shape}")

        if denoiser_type == "zimage":
            pos_ids = input_ids_lvlm[0:1]
            neg_ids = input_ids_lvlm[1:2]
            pos_attn = attention_mask[0:1]
            neg_attn = attention_mask[1:2]

            pos_embeds, _ = unwrapped_lvlm_model(
                input_ids=pos_ids,
                attention_mask=pos_attn,
                pixel_values=pixel_values,
                image_position=image_position_lvlm if 'image_position_lvlm' in dir() else image_position,
                image_grid_thw=image_grid_thw,
                ref_features_for_vlm=ref_features_for_vlm,
                vlm_residual_image_factor=args.model_config.vlm_residual_image_factor,
                siglip_hidden_states=siglip_hidden_states_moved if 'siglip_hidden_states_moved' in dir() else siglip_hidden_states,
                output_type="denoise_embeds",
            )
            neg_embeds, _ = unwrapped_lvlm_model(
                input_ids=neg_ids,
                attention_mask=neg_attn,
                pixel_values=None,
                image_position=None,
                image_grid_thw=None,
                ref_features_for_vlm=None,
                vlm_residual_image_factor=args.model_config.vlm_residual_image_factor,
                siglip_hidden_states=None,
                output_type="denoise_embeds",
            )
            lvlm_embeds = torch.cat([pos_embeds, neg_embeds], dim=0)
            prompt_embeds = lvlm_embeds[0].unsqueeze(0)
            negative_prompt_embeds = lvlm_embeds[1].unsqueeze(0)
        else:
            lvlm_embeds, _ = unwrapped_lvlm_model(
                input_ids=input_ids_lvlm,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_position=image_position_lvlm if 'image_position_lvlm' in dir() else image_position,
                image_grid_thw=image_grid_thw,
                ref_features_for_vlm=ref_features_for_vlm,
                vlm_residual_image_factor=args.model_config.vlm_residual_image_factor,
                siglip_hidden_states=siglip_hidden_states_moved if 'siglip_hidden_states_moved' in dir() else siglip_hidden_states,
                output_type="denoise_embeds",
            )
            prompt_embeds = lvlm_embeds[0].unsqueeze(0)
            negative_prompt_embeds = lvlm_embeds[1].unsqueeze(0)

    if denoiser_type == "zimage":
        if isinstance(prompt_embeds, torch.Tensor):
            pos_mask = attention_mask[0].bool()
            neg_mask = attention_mask[1].bool()
            pos_ids_raw = input_ids_lvlm[0][pos_mask]
            neg_ids_raw = input_ids_lvlm[1][neg_mask]

            image_token_str = SPACIAL_TOKEN[dataset_type]["image_token"]
            image_pad_token_id = tokenizer.convert_tokens_to_ids(image_token_str)

            pos_keep = pos_ids_raw.ne(image_pad_token_id) if isinstance(image_pad_token_id, int) and image_pad_token_id >= 0 else torch.ones_like(pos_ids_raw, dtype=torch.bool)
            neg_keep = neg_ids_raw.ne(image_pad_token_id) if isinstance(image_pad_token_id, int) and image_pad_token_id >= 0 else torch.ones_like(neg_ids_raw, dtype=torch.bool)

            pos_slice = prompt_embeds[0][pos_mask]
            neg_slice = negative_prompt_embeds[0][neg_mask]
            if torch.any(pos_keep):
                pos_slice = pos_slice[pos_keep]
            if torch.any(neg_keep):
                neg_slice = neg_slice[neg_keep]

            if getattr(args.model_config, 'filter_prompt_only', False):
                from univa.models.modeling_univa_denoise_tower import (
                    _find_tag_boundaries_by_decode,
                    _find_title_text_boundary_by_decode,
                )
                _pos_filtered_ids = pos_ids_raw[pos_keep] if torch.any(pos_keep) else pos_ids_raw
                _ps, _pe, _pos_ctxt = _find_tag_boundaries_by_decode(_pos_filtered_ids, tokenizer)
                if _ps >= 0 and _pe > _ps:
                    accelerator.print(f"[EVAL filter_prompt_only] pos: boundaries=[{_ps}:{_pe}], tokens={_pe - _ps}")
                    pos_slice = pos_slice[_ps:_pe]

                    if getattr(args.model_config, 'strip_title_from_mlp', False):
                        _prompt_ids = _pos_filtered_ids[_ps:_pe]
                        _title_idx = _find_title_text_boundary_by_decode(
                            _prompt_ids, tokenizer
                        )
                        if _title_idx > 0:
                            _kept = tokenizer.decode(_prompt_ids[:_title_idx].tolist())
                            _removed = tokenizer.decode(_prompt_ids[_title_idx:].tolist())
                            accelerator.print(
                                f"[EVAL strip_title] pos: {pos_slice.shape[0]}->{_title_idx}, "
                                f"kept='{_kept}', removed='{_removed}'"
                            )
                            pos_slice = pos_slice[:_title_idx]

                _neg_filtered_ids = neg_ids_raw[neg_keep] if torch.any(neg_keep) else neg_ids_raw
                _ns, _ne, _neg_ctxt = _find_tag_boundaries_by_decode(_neg_filtered_ids, tokenizer)
                if _ns >= 0 and _ne > _ns:
                    neg_slice = neg_slice[_ns:_ne]

            elif getattr(args.model_config, 'strip_title_from_mlp', False):
                from univa.models.modeling_univa_denoise_tower import _strip_title_text_from_sequence
                _pos_filtered_ids = pos_ids_raw[pos_keep] if torch.any(pos_keep) else pos_ids_raw
                _before_len = pos_slice.shape[0]
                pos_slice, _ts, _te = _strip_title_text_from_sequence(
                    _pos_filtered_ids, pos_slice, tokenizer
                )
                if _ts >= 0:
                    _removed_text = tokenizer.decode(_pos_filtered_ids[_ts:_te].tolist())
                    accelerator.print(
                        f"[EVAL strip_title(no_filter)] pos: {_before_len}->{pos_slice.shape[0]}, "
                        f"removed_tokens=[{_ts}:{_te}], removed_text='{_removed_text}'"
                    )
                else:
                    accelerator.print(
                        f"[EVAL strip_title(no_filter)] 未找到标题文字，保持原序列 ({_before_len} tokens)"
                    )

            prompt_embeds_tensor = pos_slice.to(dtype=weight_dtype)
            negative_prompt_embeds_tensor = neg_slice.to(dtype=weight_dtype)

            vl_embed = [prompt_embeds_tensor]
            neg_vl_embed = [negative_prompt_embeds_tensor]

            _dual_te = getattr(args.model_config, 'dual_te_fusion', False) and denoiser_type == "zimage"
            if _dual_te and pipe is not None and hasattr(pipe, 'text_encoder') and hasattr(pipe, 'tokenizer'):
                import re as _dual_re
                _text_match = _dual_re.findall(r"'([^']+)'", generated_text if 'generated_text' in dir() else "")
                if _text_match:
                    _te_text_str = "标题文字为" + ",".join([f"'{t}'" for t in _text_match]) + "。"
                    _te_chat_str = pipe.tokenizer.apply_chat_template(
                        [{"role": "user", "content": _te_text_str}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                    _te_tok = pipe.tokenizer(
                        _te_chat_str, return_tensors="pt",
                        padding=False, truncation=True, max_length=256,
                    ).to(accelerator.device)
                    with torch.no_grad():
                        _te_out = pipe.text_encoder(
                            input_ids=_te_tok.input_ids,
                            attention_mask=_te_tok.attention_mask,
                            output_hidden_states=True,
                        )
                    _te_h = _te_out.hidden_states[-2].squeeze(0)
                    _te_mask = _te_tok.attention_mask.squeeze(0).bool()
                    _te_valid = _te_h[_te_mask].to(dtype=weight_dtype)
                    vl_embed[0] = torch.cat([vl_embed[0], _te_valid], dim=0)
                else:
                    pass

        condition_image_path = image_path[0] if isinstance(image_path, (list, tuple)) and len(image_path) > 0 else (image_path if isinstance(image_path, str) else None)

        images = []
        for _ in range(args.training_config.num_validation_images):
            try:
                if condition_image_path is None:
                    raise ValueError("Z-Image 需要条件图像")
                target_width = width or args.dataset_config.width
                target_height = height or args.dataset_config.height
                cond_tensor, img_cond_pil = preprocess_image_for_zimage(
                    condition_image_path, size=(target_width, target_height),
                    device=accelerator.device, dtype=weight_dtype
                )
                cond_latents = encode_latents_for_zimage(pipe, cond_tensor, accelerator.device, weight_dtype)

                neg_cond = torch.ones_like(cond_latents) * cond_latents[:, :, 0:1, 0:1]

                _cfg_text_val = getattr(args.model_config, 'zimage_cfg_text_scale', 5.2)
                _cfg_img_val = getattr(args.model_config, 'zimage_cfg_image_scale', 0.8)
                cfg_target = getattr(args.model_config, 'validation_guidance_scale', 3.0)
                do_cfg = cfg_target > 1.0

                main_generator = torch.Generator(device=accelerator.device).manual_seed(42)
                zimage_latents = torch.randn(
                    cond_latents.shape, generator=main_generator,
                    device=accelerator.device, dtype=weight_dtype
                )

                num_inference_steps = 30
                pipe.scheduler.set_timesteps(num_inference_steps, device=accelerator.device)
                timesteps, _ = retrieve_timesteps_for_zimage(pipe.scheduler, num_inference_steps, accelerator.device, None)

                with torch.no_grad():
                    neg_cond_unsq = neg_cond.squeeze().unsqueeze(1).to(dtype=weight_dtype)
                    cur_cond = cond_latents.squeeze().unsqueeze(1).to(dtype=weight_dtype)
                    denoise_pbar = tqdm(
                        enumerate(timesteps), total=len(timesteps),
                        desc="  \033[33m⚡ Denoising\033[0m",
                        bar_format="  {l_bar}\033[35m{bar}\033[0m| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                        ncols=80, leave=False,
                    )
                    for i_step, t in denoise_pbar:
                        cur_noisy = zimage_latents.squeeze().unsqueeze(1).to(dtype=weight_dtype)
                        cur_cap = vl_embed[0]
                        t_float = t.item() if isinstance(t, torch.Tensor) else t
                        t_normalized = (1000.0 - t_float) / 1000.0

                        if do_cfg:
                            neg_cap = neg_vl_embed[0]
                            model_input_list = [
                                [cur_cond, cur_noisy],
                                [cur_cond, cur_noisy],
                                [neg_cond_unsq, cur_noisy],
                            ]
                            cap_feats_list = [
                                [cur_cap, cur_cap],
                                [neg_cap, neg_cap],
                                [cur_cap, cur_cap],
                            ]
                            image_noise_mask = [[0, 1], [0, 1], [0, 1]]
                            n_paths = 3
                            t_tensor = torch.tensor(
                                [t_normalized] * n_paths, device=accelerator.device, dtype=weight_dtype
                            )
                        else:
                            model_input_list = [[cur_cond, cur_noisy]]
                            cap_feats_list = [[cur_cap, cur_cap]]
                            image_noise_mask = [[0, 1]]
                            t_tensor = torch.tensor([t_normalized], device=accelerator.device, dtype=weight_dtype)

                        with torch.amp.autocast(device_type="cuda", dtype=weight_dtype):
                            model_out_list = pipe.transformer(
                                x=model_input_list, t=t_tensor,
                                cap_feats=cap_feats_list,
                                image_noise_mask=image_noise_mask,
                                siglip_feats=None, return_dict=False
                            )[0]

                        if do_cfg:
                            pos_out = model_out_list[0].float()
                            neg_out = model_out_list[1].float()
                            neg_out2 = model_out_list[2].float()
                            noise_pred = pos_out + _cfg_text_val * (pos_out - neg_out) + _cfg_img_val * (pos_out - neg_out2)
                        else:
                            noise_pred = model_out_list[0].float()

                        noise_pred = -noise_pred.squeeze(1)
                        zimage_latents = pipe.scheduler.step(noise_pred, t, zimage_latents, return_dict=False)[0]
                        denoise_pbar.set_postfix_str(f"t={t_float:.0f}")

                        if i_step == 0:
                            accelerator.print(
                                f"  step {i_step}: t={t_float:.1f}, "
                                f"noise_pred mean={noise_pred.float().mean():.4f} std={noise_pred.float().std():.4f}"
                            )
                        elif i_step == len(timesteps) - 1:
                            accelerator.print(
                                f"  step {i_step}: t={t_float:.1f}, "
                                f"latents mean={zimage_latents.float().mean():.4f} std={zimage_latents.float().std():.4f}"
                            )

                with torch.no_grad():
                    zimage_latents = (zimage_latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
                    latents_final = zimage_latents.to(pipe.vae.dtype).detach()
                    image = pipe.vae.decode(latents_final, return_dict=False)[0]
                    generated_image = pipe.image_processor.postprocess(image, output_type='pil')[0]
                images.append(generated_image)
            except Exception as e:
                accelerator.print(f"⚠️ Z-Image 图像生成失败: {e}")
                import traceback
                accelerator.print(f"详细错误: {traceback.format_exc()}")
                images.append(Image.new('RGB', (width or args.dataset_config.width, height or args.dataset_config.height), color=(0, 0, 0)))
    else:
        if not only_use_t5:
            if t5_prompt_embeds is not None:
                prompt_embeds = torch.concat([prompt_embeds, t5_prompt_embeds], dim=1)
                negative_prompt_embeds = torch.concat(
                    [negative_prompt_embeds, negative_t5_prompt_embeds], dim=1
                )
        else:
            prompt_embeds = t5_prompt_embeds
            negative_prompt_embeds = negative_t5_prompt_embeds
            prompt = t5_prompt

        condition = [(product_img, 1), (ocr_img, 2)]
        images = [
            generate(
                pipeline = pipe,
                prompt_embeds=prompt_embeds.to(pooled_prompt_embeds.dtype),
                pooled_prompt_embeds=pooled_prompt_embeds[0].unsqueeze(0),
                height=height or args.dataset_config.height,
                width=width or args.dataset_config.width,
                generator=generator,
                latents=latents,
                conditions=condition,
                num_inference_steps=28,
            ).images[0]
            for _ in range(args.training_config.num_validation_images)
        ]

    if accelerator.is_main_process:
        for tracker in accelerator.trackers:
            phase_name = phase_name or "validation"
            if tracker.name == "wandb":
                tracker.log(
                    {
                        phase_name: [
                            wandb.Image(image, caption=f"{i}: {prompt}")
                            for i, image in enumerate(images)
                        ]
                    }
                )

    return generated_text, images, siglip_img, pred_parsed, ocr_img_origin

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    schema = OmegaConf.structured(UnivaTrainingDenoiseConfig)
    conf = OmegaConf.merge(schema, config)
    main(conf, attn_implementation="sdpa")
