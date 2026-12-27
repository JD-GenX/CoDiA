from typing import Any, Callable, Optional, List

import torch
from transformers import PreTrainedTokenizer
from torch.utils.data import Dataset
from tqdm import tqdm
import json
import os
from PIL import Image, ImageFilter, ImageDraw, ImageOps
from univa.utils.prompter import Prompter
import numpy as np
from einops import rearrange
import random
from copy import deepcopy

from qwen_vl_utils.vision_process import to_rgb, smart_resize, fetch_video
from univa.utils.constant import SPACIAL_TOKEN, GENERATE_TOKEN
from univa.utils.get_mask import get_weight_mask
from univa.utils.get_ocr import get_ocr_result
from fractions import Fraction
from torchvision.transforms import functional, InterpolationMode
from torchvision import transforms
from io import BytesIO
import base64
import requests
import torch
from PIL import Image
from torchvision import io, transforms
from typing import Optional
from diffusers.image_processor import VaeImageProcessor

def get_aspect_ratio(img):
    width, height = img.size
    return Fraction(width, height).limit_denominator()


def has_same_aspect_ratio(img1, img2):
    if not isinstance(img1, Image.Image):
        img1 = Image.open(img1).convert("RGB")
    if not isinstance(img2, Image.Image):
        img2 = Image.open(img2).convert("RGB")
    ratio1 = get_aspect_ratio(img1)
    ratio2 = get_aspect_ratio(img2)
    return ratio1 == ratio2


def has_same_resolution(img1, img2):
    if not isinstance(img1, Image.Image):
        img1 = Image.open(img1).convert("RGB")
    if not isinstance(img2, Image.Image):
        img2 = Image.open(img2).convert("RGB")
    return img1.size == img2.size

def format_layout_info(ref_exps: List[List[int]], ocr_pos: List[List[int]], ocr_text: List[str]) -> str:
    def format_coordinates(coords: List[int], text: str = None) -> str:
        if len(coords) != 4:
            return ','.join(map(str, coords))

        x1, y1, x2, y2 = coords

        if text:
            return f"[{x1},{y1},{x2},{y2}]{text}"
        else:
            return f"[{x1},{y1},{x2},{y2}]"

    layout_parts = []

    if ref_exps and len(ref_exps) > 0:
        obj_coords = format_coordinates(ref_exps[0])
        layout_parts.append(f"<product>{obj_coords}</product>")

    if ocr_pos:
        for i, (pos, text) in enumerate(zip(ocr_pos, ocr_text)):
            text_coords = format_coordinates(pos, text)
            layout_parts.append(f"<text>{text_coords}</text>")

    return ''.join(layout_parts)


class Qwen2VLDataset(Dataset):
    def __init__(
        self,
        dataset_type: str,
        data_txt: str,
        transform: Callable,
        tokenizer: PreTrainedTokenizer,
        prompter: Prompter,
        image_processor: Callable,
        processor: Callable = None,
        min_pixels: int = 384 * 384,
        max_pixels: int = 384 * 384,
        image_token_length: int = 729,
        only_generated_task: bool = False,
        drop_prompt_rate: float = 0.0,
        joint_ref_feature: bool = False,
        anyres: bool = False,
        mask_weight_type: str = "log",
        siglip_processor: Callable = None,
        ocr_enhancer: bool = False,
        random_data: bool = False,
        maxnum_per_data: int = -1,
        notry: bool = False,
    ):
        assert (
            dataset_type == "qwen2vl" or dataset_type == "qwen2p5vl"
        ), "dataset_type == 'qwen2vl' or dataset_type == 'qwen2p5vl'"
        self.datasets = data_txt


        self.data = []
        self._load_data(maxnum_per_data)

        self.transform = transform
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.prompter = prompter
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.image_token = SPACIAL_TOKEN[dataset_type]["image_token"]
        self.image_begin_token = SPACIAL_TOKEN[dataset_type]["image_begin_token"]
        self.image_end_token = SPACIAL_TOKEN[dataset_type]["image_end_token"]
        self.generated_image_token = GENERATE_TOKEN
        self.image_processor = processor.image_processor
        self.autopp_image_processor = VaeImageProcessor(vae_scale_factor=16, do_resize=True,
                                                        do_convert_rgb=True)
        self.factor = 2

        self.only_generated_task = only_generated_task
        self.drop_prompt_rate = drop_prompt_rate
        if self.drop_prompt_rate > 0:
            assert (
                self.only_generated_task
            ), "Only generated task is supported when drop_prompt_rate > 0"
        self.mask_weight_type = mask_weight_type
        self.siglip_processor = siglip_processor
        self.ocr_enhancer = ocr_enhancer
        self.random_data = random_data
        self.notry = notry

        assert self.image_token in self.tokenizer.get_vocab()
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)

        self.image_begin_token_id = self.tokenizer.convert_tokens_to_ids(
            self.image_begin_token
        )
        assert isinstance(
            self.image_begin_token_id, int
        ), f"tokenizer miss image begin token `{self.image_begin_token}`"
        self.image_end_token_id = self.tokenizer.convert_tokens_to_ids(
            self.image_end_token
        )
        assert isinstance(
            self.image_end_token_id, int
        ), f"tokenizer miss image end token `{self.image_end_token}`"

    def _load_data(self, maxnum_per_data=-1):
        with open(self.datasets, "r")  as f:
            data = json.load(f)

        dataset_data = []
        for line in tqdm(data):
            if line['f_path_white'] != '':
                line["image"] = [line["f_path_white"], line["f_path"]]
            else:
                line["image"] = [line["f_path_trans"], line["f_path"]]
            line["need_weight"] = "false"
            dataset_data.append(line)

        self.data.extend(dataset_data)
        print(f"Collected data: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def _get_random_data(
        self,
    ):

        prompt = self.prompter(
            [
                {"from": "system", "value": "You are a helpful assistant."},
                {
                    "from": "user",
                    "value": f"test an image {self.image_token}",
                },
            ]
        )
        input_ids = self.tokenizer.batch_encode_plus(
            [prompt],
            return_tensors="pt",
            truncation=False,
        ).input_ids
        labels = input_ids

        width, height = 448, 448
        random_data = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        image = Image.fromarray(random_data, "RGB")

        image_slice = [image]
        image_dict = self._load_image(
            image_slice,
            self.max_pixels,
            self.min_pixels,
            processor=self.processor,
            image_token=self.image_token,
            factor=self.factor,
            last_image=image,
            vae_image_transform=self.transform,
            drop_prompt=False,
            prompt=prompt,
            mask_weight_type=self.mask_weight_type,
            siglip_processor=self.siglip_processor,
        )

        image_token_lengths = image_dict["image_token_lengths"]
        pixel_values = image_dict["pixel_values"]
        image_grid_thw = image_dict["image_grid_thw"]
        ref_pixel_values = image_dict["ref_pixel_values"]
        pil_pixel_values = image_dict["pil_pixel_values"]
        siglip_pixel_values = image_dict["siglip_pixel_values"]
        weights = image_dict["weights"]

        input_ids, labels, image_position = self._process_image_token(
            input_ids,
            labels=labels,
            image_token_id=self.image_token_id,
            image_begin_token_id=self.image_begin_token_id,
            image_end_token_id=self.image_end_token_id,
            image_token_lengths=image_token_lengths,
        )

        generated_image = torch.randn(3, 512, 512)

        return_data = {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_position": image_position,
            "image_grid_thw": image_grid_thw,
            "prompt": prompt,
            "ref_pixel_values": ref_pixel_values,
            "pil_pixel_values": pil_pixel_values,
            "siglip_pixel_values": siglip_pixel_values,
            "weights": weights,
            "generated_image": generated_image,
        }
        return return_data


    def getitem(self, data):
        conversations = []
        prompt = ""

        sku_title = data['sku_title_cn']
        gt_title = data['gt_title_cn']
        word_list = data.get('word_list', '')
        ocr_text = data.get('text_on_img', [])

        prompt = data.get('prompt', '')

        _prompt_text = prompt.rstrip()
        if ocr_text:
            text_elements = ",".join([f"'{t}'" for t in ocr_text])
            gpt_response = f"<title>{gt_title}</title><prompt>画面场景为{_prompt_text}标题文字为{text_elements}。</prompt>"
        else:
            gpt_response = f"<title>{gt_title}</title><prompt>画面场景为{_prompt_text}标题文字为。</prompt>"

        human_value = (
            f"<image>\n这项任务包括生成产品标语、选择文案、根据产品营销信息生成图片提示词。"
            f"首先，根据提供的产品外观图和产品标题{sku_title}生成产品标语。"
            f"其次，从提供的产品文案候选集{word_list}中选择不超过3篇文案用于在图片上展示。"
            f"最后，参考条件图中的商品，严格保持其外观，根据图像生成商品的背景提示词，帮助生成有质量的商品广告图像。"
            f"输出格式必须完全符合以下要求，不包含任何其他文本："
            f"<title>slogan_here</title><prompt>画面场景为image_prompt_here，标题文字为'文案1','文案2',....,'文案n'。</prompt>."
        )

        data["conversations"] = [
                    {
                        "from": "human",
                        "value": human_value,
                    },
                    {
                        "from": "gpt",
                        "value": gpt_response + ' ' + self.generated_image_token,
                    },
                ]

        for item in data["conversations"]:
            if item["from"] == "human":
                role = self.prompter.user_role
                prompt = item["value"]
            elif item["from"] == "gpt":
                role = self.prompter.assistant_role
            else:
                raise ValueError(f"Unknown role: {item['from']}")
            conversations.append({"from": role, "value": item["value"]})
        assert prompt != "", "prompt != ''"
        origin_prompt = deepcopy(prompt)
        prompt = prompt.replace("<image>", "").replace("\n", "")

        drop_prompt = False
        if False:
            if self.drop_prompt_rate < random.random():
                prompt_list = self.prompter.get_train_prompt(conversations)
            else:
                drop_prompt = True
                num_images = ("".join([i["value"] for i in conversations])).count(
                    "<image>"
                )
                prompt_list = [
                    {
                        "from": self.prompter.system_role,
                        "value": "You are a helpful assistant.",
                    },
                    {
                        "from": self.prompter.user_role,
                        "value": "Generate an image.",
                    },
                    {
                        "from": self.prompter.assistant_role,
                        "value": self.generated_image_token,
                    },
                ]
                prompt_list = self.prompter.get_train_prompt(prompt_list)
        else:
            prompt_list = self.prompter.get_train_prompt(conversations)

        input_ids = []
        labels = []
        has_generated_image = False
        cur_i = 0
        for item in prompt_list:
            item["prompt"] = item["prompt"].replace("<image>", self.image_token)

            if (
                self.generated_image_token in item["prompt"]
            ):
                assert (
                    item["from"] == self.prompter.assistant_role
                ), "Generated image token must be in assistant role"
                assert (
                    f"{self.generated_image_token}{self.prompter.eos_token}"
                    in item["prompt"]
                ), "Generated image token must in end of prompt"

                item["prompt"] = item["prompt"].replace(
                    f"{self.generated_image_token}{self.prompter.eos_token}",
                    self.image_begin_token,
                )
                has_generated_image = True

            if self.ocr_enhancer and (self.image_token in item["prompt"]):
                if not has_generated_image:
                    num_img = item["prompt"].count(self.image_token)
                    ocr_sentences = []
                    for i in range(num_img):
                        ocr_sentences.append(
                            get_ocr_result(data["image"][cur_i], cur_i)
                        )
                        cur_i += 1
                    ocr_sentences = "\n".join(ocr_sentences)
                    if len(ocr_sentences.split()) > 256:
                        print(
                            f"ocr_sentences too long, total len {len(ocr_sentences.split())} trunk first 256"
                        )
                        ocr_sentences = " ".join(ocr_sentences.split()[:256])
                    assert (
                        item["prompt"][-len(self.prompter.eos_token) :]
                        == self.prompter.eos_token
                    ), "item['prompt'][-len(self.prompter.eos_token):] == self.prompter.eos_token"
                    assert (
                        item["prompt"].count(self.prompter.eos_token) == 1
                    ), "item['prompt'].count(self.prompter.eos_token) == 1"
                    item["prompt"] = item["prompt"].replace(
                        self.prompter.eos_token,
                        f"{ocr_sentences} {self.prompter.eos_token}",
                    )

            tokenized_item = self.tokenizer(
                item["prompt"],
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            )


            if item["is_labels"]:
                labels.append(tokenized_item.input_ids)
            else:
                labels.append(torch.full_like(tokenized_item.input_ids, -100))
            input_ids.append(tokenized_item.input_ids)

        if (
            self.only_generated_task and not has_generated_image
        ):
            raise ValueError(
                f"Only generated task is not supported. But this prompt not contains generated image token: {prompt_list[0]['prompt']}"
            )

        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)

        if has_generated_image:
            image_slice = data["image"][:-1]
        else:
            image_slice = data["image"]

        image_dict = self._load_image(
            image_slice,
            self.max_pixels,
            self.min_pixels,
            processor=self.processor,
            image_token=self.image_token,
            factor=self.factor,
            last_image=data["image"][-1] if has_generated_image else None,
            vae_image_transform=self.transform,
            drop_prompt=drop_prompt,
            prompt=prompt,
            mask_weight_type=self.mask_weight_type,
            siglip_processor=self.siglip_processor,
            need_weight=data["need_weight"],
            max_ratio=data["max_ratio"],
            relocate_siglip_path = data["f_path_siglip"]
        )

        image_token_lengths = image_dict["image_token_lengths"]
        pixel_values = image_dict["pixel_values"]
        image_grid_thw = image_dict["image_grid_thw"]
        ref_pixel_values = image_dict["ref_pixel_values"]
        pil_pixel_values = image_dict["pil_pixel_values"]
        siglip_pixel_values = image_dict["siglip_pixel_values"]
        weights = image_dict["weights"]

        input_ids, labels, image_position = self._process_image_token(
            input_ids,
            labels=labels,
            image_token_id=self.image_token_id,
            image_begin_token_id=self.image_begin_token_id,
            image_end_token_id=self.image_end_token_id,
            image_token_lengths=image_token_lengths,
        )

        return_data = {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_position": image_position,
            "image_grid_thw": image_grid_thw,
            "prompt": prompt,
            "ref_pixel_values": ref_pixel_values,
            "pil_pixel_values": pil_pixel_values,
            "siglip_pixel_values": siglip_pixel_values,
            "weights": weights,
            "origin_prompt": origin_prompt,
            "image_paths": data["image"],
            "f_path_trans": data.get("f_path_trans", data["image"][0] if data["image"] else ""),
            "gt_title": data['gt_title_cn'],
            "word_list": data['word_list'],
            "sku_title": data['sku_title_cn'],
            "text_on_img": data.get('text_on_img', [])
        }

        if has_generated_image:
            image = Image.open(data["image"][-1]).convert("RGB")
            ori_width, ori_height = image.size
            image_tensor = torch.tensor(np.array(image)) / 255.0
            image_tensor = rearrange(image_tensor, "h w c -> c h w")
            return_data["generated_image"] = self.transform(image_tensor)

            _, height, width = return_data["generated_image"].shape
            target_image = self.autopp_image_processor.preprocess(image, width=width, height=height).squeeze(0)
            condition_image_raw = Image.open(data["f_path_trans"]).convert('RGBA')
            alpha = condition_image_raw.split()[3]
            mask = condition_image_raw.split()[-1].point(lambda a: 255 if a >= 200 else 0)
            background = Image.new('RGBA', condition_image_raw.size, (0, 0, 0, 255))
            background.paste(condition_image_raw, (0, 0), mask)
            condition_image = background.convert('RGB')
            w, h = condition_image.size
            if abs(w/h - width/height) > 0.02:
                if width/w > height/h:
                    pad = int((width * h / height - w)/2)
                    condition_image = ImageOps.expand(condition_image, border=(pad, 0, pad, 0))
                else:
                    pad = int((height * w / width - h)/2)
                    condition_image = ImageOps.expand(condition_image, border=(0, pad, 0, pad))
            condition_image = condition_image.resize((width, height), Image.LANCZOS)
            ocr_image = Image.open(data["f_ocr_path"]).convert('RGB').resize((width, height))

            x_ratio, y_ratio = width / ori_width, height / ori_height
            ocr_mask, tensor_bboxes = self.create_mask_from_ocr(data['ocr_pos'], x_ratio, y_ratio, width, height)


            conditions = [(condition_image.convert('RGB'), 1)]
            cond_tensors, cond_types = self.preprocess_conditions(conditions, width, height)

            ocr_mask = transforms.Resize((width, height), interpolation=InterpolationMode.NEAREST)(ocr_mask)
            ocr_mask = transforms.ToTensor()(ocr_mask)

            return_data['text_mask'] = ocr_mask
            return_data['condition_latents'] = cond_tensors
            return_data['condition_types'] = cond_types
            return_data['bboxes'] = tensor_bboxes

        else:
            return_data["generated_image"] = []

        return return_data

    def preprocess_conditions(self, conditions, width, height):
        conditioning_tensors = []
        conditions_types = []
        for cond in conditions:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            image_tensor = transform(cond[0]).unsqueeze(0)
            conditioning_tensors.append(image_tensor.squeeze(0))
            conditions_types.append(cond[1])
        return torch.stack(conditioning_tensors, dim=0), conditions_types


    def __getitem__(self, idx):
        if self.random_data:
            return self._get_random_data()

        data: Any = self.data[idx]
        return self.getitem(data)

    @staticmethod
    def create_mask_from_ocr(ocr_results, x_ratio, y_ratio, width, height):
        mask = Image.new('L', (width, height), color=0)
        draw = ImageDraw.Draw(mask)

        bboxes = []
        for bbox in ocr_results:
            if len(bbox) == 4:
                x_min, y_min, x_max, y_max = bbox
                x_min = int(x_min * x_ratio)
                y_min = int(y_min * y_ratio)
                x_max = int(x_max * x_ratio)
                y_max = int(y_max * y_ratio)
                x_min = max(0, x_min - 8)
                y_min = max(0, y_min - 8)
                x_max = min(width, x_max + 8)
                y_max = min(height, y_max + 8)
                draw.rectangle((x_min, y_min, x_max, y_max), fill=255)
                bboxes.append([x_min, y_min, x_max, y_max])
            elif len(bbox) >= 6 and len(bbox) % 2 == 0:
                points = []
                for i in range(0, len(bbox), 2):
                    x = int(bbox[i] * x_ratio)
                    y = int(bbox[i + 1] * y_ratio)
                    points.append((x, y))

                draw.polygon(points, fill=255)

                xs, ys = zip(*points)
                x_min, y_min, x_max, y_max = min(xs), min(ys), max(xs), max(ys)
                bboxes.append([x_min, y_min, x_max, y_max])
            else:
                continue

        if bboxes:
            tensor_bboxes = torch.tensor(bboxes, dtype=torch.float32)
        else:
            tensor_bboxes = torch.zeros((0, 4), dtype=torch.float32)

        if tensor_bboxes.shape[0] < 50:
            padding = torch.zeros((50 - tensor_bboxes.shape[0], 4), dtype=torch.float32)
            tensor_bboxes = torch.cat((tensor_bboxes, padding), dim=0)
        elif tensor_bboxes.shape[0] > 50:
            tensor_bboxes = tensor_bboxes[:50]

        return mask, tensor_bboxes

    @staticmethod
    def _load_image(
        image_slice: List[str],
        max_pixels: int = 448 * 448,
        min_pixels: int = 448 * 448,
        processor: Callable = None,
        image_processor: Callable = None,
        image_token_lengths: int = 729,
        image_token: str = "<|image_pad|>",
        factor: int = 1,
        last_image: Optional[str] = None,
        vae_image_transform: Callable = None,
        drop_prompt: bool = False,
        prompt: str = "",
        mask_weight_type: str = None,
        siglip_processor: Callable = None,
        need_weight: str = "true",
        max_ratio: float = 1.0,
        relocate_siglip_path: str = None,
    ):
        resize_ref_image = False
        pil_pixel_values_last = []
        if last_image is not None:
            last_vision_infos = dict(
                image=last_image, min_pixels=min_pixels, max_pixels=max_pixels
            )
            last_image_inputs, last_video_inputs = process_vision_info(
                [last_vision_infos], factor=factor
            )

            pil_pixel_values_last.append(last_image_inputs[0])

            if not all(
                [
                    has_same_resolution(image_path, last_image)
                    for image_path in image_slice
                ]
            ):
                resize_ref_image = True
                resize_w, resize_h = last_image_inputs[0].size

        image_token_lengths = []
        pixel_values = []
        image_grid_thw = []
        ref_pixel_values = []
        pil_pixel_values = []
        siglip_pixel_values = []
        for image_path in image_slice:
            vision_infos = dict(
                image=image_path, min_pixels=min_pixels, max_pixels=max_pixels
            )

            if resize_ref_image:
                vision_infos.update(
                    dict(resized_height=resize_h, resized_width=resize_w)
                )
            image_inputs, video_inputs = process_vision_info(
                [vision_infos], factor=factor, max_ratio=max_ratio
            )
            inputs = processor(
                text=[f"dummy {image_token}"],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )

            if not drop_prompt:
                pixel_values.append(
                    inputs.pixel_values
                )
                image_grid_thw.append(
                    inputs.image_grid_thw
                )
                image_token_length = (
                    inputs.input_ids[0]
                    == processor.tokenizer.convert_tokens_to_ids(image_token)
                ).sum()
                image_token_lengths.append(image_token_length)

            image_tensor = (
                torch.tensor(np.array(image_inputs[0])) / 255.0
            )
            image_tensor = rearrange(image_tensor, "h w c -> 1 c h w")
            if vae_image_transform is not None:
                image_tensor = (image_tensor - 0.5) / 0.5
            pil_pixel_values.append(image_inputs[0])

            if siglip_processor is not None:
                siglip_path = relocate_siglip_path if relocate_siglip_path is not None else image_path
                siglip_pixel_value = siglip_processor.preprocess(
                    images=(
                        Image.open(siglip_path).convert("RGB")
                        if isinstance(siglip_path, str)
                        else image_path
                    ),
                    do_resize=True,
                    return_tensors="pt",
                    do_convert_rgb=True,
                ).pixel_values
                if drop_prompt:
                    siglip_pixel_values.append(torch.zeros_like(siglip_pixel_value))
                else:
                    siglip_pixel_values.append(siglip_pixel_value)
            if drop_prompt:
                ref_pixel_values.append(torch.zeros_like(image_tensor))
            else:
                ref_pixel_values.append(image_tensor)

        if len(pixel_values) > 0:
            pixel_values = torch.concat(pixel_values)
            image_grid_thw = torch.concat(
                image_grid_thw
            )
        ref_pixel_values = []
        if len(siglip_pixel_values) > 0:
            siglip_pixel_values = torch.concat(siglip_pixel_values)

        pil_pixel_values = pil_pixel_values + pil_pixel_values_last

        if mask_weight_type is not None:
            _, weights = get_weight_mask(
                pil_pixel_values, prompt, mask_weight_type, need_weight
            )
            if need_weight.lower() == "false":
                assert torch.all(weights == 1)
        else:
            weights = []
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "image_token_lengths": image_token_lengths,
            "ref_pixel_values": ref_pixel_values,
            "pil_pixel_values": pil_pixel_values,
            "siglip_pixel_values": siglip_pixel_values,
            "weights": weights,
        }

    @staticmethod
    def _process_image_token(
        input_ids: torch.Tensor,
        image_token_id: int,
        image_begin_token_id: int,
        image_end_token_id: int,
        image_token_lengths: List[int],
        labels: Optional[torch.Tensor] = None,
    ):
        image_token_indices = (input_ids == image_token_id).nonzero(as_tuple=True)
        image_position = []
        offset = 0
        cur_i = 0
        if isinstance(image_token_lengths, int):
            image_token_lengths = [image_token_lengths] * len(image_token_indices[1])
        for idx in image_token_indices[1]:
            image_token_length = image_token_lengths[cur_i]
            adjusted_idx = idx + offset
            assert (
                input_ids[0, adjusted_idx] == image_token_id
            ), "assert input_ids[0, adjusted_idx] == image_token_id"

            input_ids = torch.cat(
                [
                    input_ids[:, :adjusted_idx],
                    input_ids.new_full(
                        (1, 1), image_begin_token_id
                    ),
                    input_ids.new_full(
                        (1, image_token_length), image_token_id
                    ),
                    input_ids.new_full((1, 1), image_end_token_id),
                    input_ids[:, adjusted_idx + 1 :],
                ],
                dim=1,
            )
            if labels is not None:
                labels = torch.cat(
                    [
                        labels[:, :adjusted_idx],
                        labels.new_full(
                            (1, 1), image_begin_token_id
                        ),
                        labels.new_full((1, image_token_length), -100),
                        labels.new_full((1, 1), -100),
                        labels[:, adjusted_idx + 1 :],
                    ],
                    dim=1,
                )

            adjusted_idx += 1
            image_position.append(adjusted_idx.item())
            offset += image_token_length - 1
            offset += 2

            cur_i += 1

        return input_ids, labels, image_position

def adjust_online_trans(trans_img, max_ratio):
    w, h = trans_img.size
    alpha = trans_img.split()[3]
    y_coord, x_coord = np.where(np.array(alpha) > 50)

    min_x = np.min(x_coord)
    max_x = np.max(x_coord)
    min_y = np.min(y_coord)
    max_y = np.max(y_coord)
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    crop_img = trans_img.crop((min_x, min_y, max_x, max_y))
    crop_x = max_x - min_x
    crop_y = max_y - min_y

    if (crop_x)/w> (crop_y)/h:
        if (crop_x)/w > max_ratio:
            crop_img = crop_img.resize((int(max_ratio*w), int(crop_y*max_ratio*w/crop_x)))
    else:
        if crop_y/h>max_ratio:
            crop_img = crop_img.resize((int(max_ratio*h*crop_x/crop_y), int(max_ratio*h)))


    background = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    background.paste(crop_img, (int(center_x - crop_img.size[0] / 2), int(center_y - crop_img.size[1] / 2)))
    return background

def transparent_to_white(input_path, no_text=True, max_ratio=1.0, alpha_threshold=200):
    img = Image.open(input_path).convert("RGBA")

    if no_text:
        img = adjust_online_trans(img, max_ratio)

    if alpha_threshold is not None:
        img_np = np.array(img)
        if img_np.shape[-1] == 4:
            img_np[img_np[:, :, 3] < alpha_threshold, 3] = 0
            img = Image.fromarray(img_np)

    black_bg = Image.new("RGBA", img.size, (0, 0, 0, 0))

    merged = Image.alpha_composite(black_bg, img)

    merged = merged.convert("RGB")

    return merged

def fetch_image(
    ele: dict[str, str | Image.Image], size_factor: int = 28, max_ratio: float = 1.0
) -> Image.Image:
    if "image" in ele:
        image = ele["image"]
    else:
        image = ele["image_url"]
    image_obj = None
    if isinstance(image, Image.Image):
        image_obj = image
    elif image.startswith("http://") or image.startswith("https://"):
        response = requests.get(image, stream=True)
        image_obj = Image.open(BytesIO(response.content))
    elif image.startswith("file://"):
        image_obj = Image.open(image[7:])
    elif image.startswith("data:image"):
        if "base64," in image:
            _, base64_data = image.split("base64,", 1)
            data = base64.b64decode(base64_data)
            image_obj = Image.open(BytesIO(data))
    else:
        image_obj = transparent_to_white(image, max_ratio=max_ratio)

    if image_obj is None:
        raise ValueError(
            f"Unrecognized image input, support local path, http url, base64 and PIL.Image, got {image}"
        )
    image = to_rgb(image_obj)
    if "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = smart_resize(
            ele["resized_height"],
            ele["resized_width"],
            factor=size_factor,
        )
    else:
        width, height = image.size
        min_pixels = ele.get("min_pixels")
        max_pixels = ele.get("max_pixels")
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=size_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    image = image.resize(
        (resized_width, resized_height), resample=Image.Resampling.BICUBIC
    )

    return image


def process_vision_info(
    vision_infos: list,
    return_video_kwargs: bool = False,
    factor: int = 1,
    max_ratio: float = 1.0,
) -> tuple[
    list[Image.Image] | None,
    list[torch.Tensor | list[Image.Image]] | None,
    Optional[dict],
]:

    image_inputs = []
    video_inputs = []
    video_sample_fps_list = []
    for vision_info in vision_infos:
        if "image" in vision_info or "image_url" in vision_info:
            image_inputs.append(fetch_image(vision_info, size_factor=28 * factor, max_ratio=max_ratio))
        elif "video" in vision_info:
            video_input, video_sample_fps = fetch_video(
                vision_info, return_video_sample_fps=True
            )
            video_sample_fps_list.append(video_sample_fps)
            video_inputs.append(video_input)
        else:
            raise ValueError("image, image_url or video should in content.")
    if len(image_inputs) == 0:
        image_inputs = None
    if len(video_inputs) == 0:
        video_inputs = None
    if return_video_kwargs:
        return image_inputs, video_inputs, {"fps": video_sample_fps_list}
    return image_inputs, video_inputs


if __name__ == '__main__':
    from univa.utils.prompter import PROMPT_TYPE, Qwen2Prompter
    from torchvision import transforms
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
    print('Finish creating transform...')
    dataset_type = "qwen2p5vl"
    processor = AutoProcessor.from_pretrained(os.environ["QWEN_VL_DIR"])
    print('Finish loading processor...')
    lvlm_tokenizer = processor.tokenizer
    image_processor = processor.image_processor
    prompter = PROMPT_TYPE[dataset_type]()
    print('Finish creating tokenizer, image_processor, prompter...')
    print('Start testing dataset...')
    dataset = Qwen2VLDataset(
        dataset_type = dataset_type,
        data_txt=os.environ.get("EVAL_DATA", "./data/eval_dataset.json"),
        transform=transform,
        tokenizer=lvlm_tokenizer,
        image_processor=image_processor,
        prompter=prompter
        )
