"""Rank image-title pairs for each product with a CoDiA reward model."""

import argparse
import json
from pathlib import Path


def labels(count):
    if count not in (2, 3, 4):
        raise ValueError("Provide two to four image-title pairs per product")
    return "ABCD"[:count]


def build_prompt(titles):
    if not isinstance(titles, (list, tuple)):
        raise ValueError("Expected a list of titles")
    letters = labels(len(titles))
    if any(not isinstance(t, str) or not t.strip() for t in titles):
        raise ValueError("Each candidate needs a non-empty title")
    pairs = "，".join(f'图{letter}的标题是"{title}"' for letter, title in zip(letters, titles))
    return (
        f"这里有{len(titles)}个图, 其中{pairs}，请判断哪个图文组合的点击率会更高，"
        f"给出排序，例如{'>'.join(letters)}，给出结果，不需要解释"
    )


def prepare_record(row, base_dir, image_root=None):
    if not isinstance(row, dict):
        raise ValueError("Expected a product record")
    root = Path(image_root if image_root is not None else base_dir)
    if "candidates" in row:
        items = row["candidates"]
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise ValueError("Expected a list of candidates")
        images = [item.get("image") for item in items]
        question = build_prompt([item.get("title") for item in items])
    else:
        images = row.get("image")
        turns = row.get("conversations")
        if not isinstance(images, list) or not isinstance(turns, list) or not turns:
            raise ValueError("Provide candidates or images and a conversation")
        labels(len(images))
        first = turns[0]
        if not isinstance(first, dict) or first.get("from", "human") not in ("human", "user"):
            raise ValueError("Expected a user question in the first turn")
        question = first.get("value")
        if not isinstance(question, str) or not question.replace("<image>\n", "").strip():
            raise ValueError("Expected a non-empty ranking question")
        question = question.replace("<image>\n", "")

    if any(not isinstance(name, str) or not name.strip() for name in images):
        raise ValueError("Each candidate needs an image path")
    if "candidates" not in row and image_root is not None:
        images = [Path(name).name for name in images]
    return [root / name for name in images], question


def parse_ranking(text, count):
    letters = labels(count)
    order = [item.strip() for item in text.split(">")] if isinstance(text, str) else []
    if sorted(order) != list(letters):
        raise ValueError(f"Expected each of {letters} once in the ranking, got {text!r}")
    rewards = [1 - order.index(letter) / count for letter in letters]
    return ">".join(order), rewards


def make_inputs(processor, paths, question):
    from PIL import Image

    content = []
    for path in paths:
        with Image.open(path) as image:
            content.append({"type": "image", "image": image.convert("RGB")})
    content.append({"type": "text", "text": question})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    )


def rank_record(model, processor, row, base_dir, image_root=None):
    import torch

    paths, question = prepare_record(row, base_dir, image_root)
    inputs = make_inputs(processor, paths, question).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=128, do_sample=False, num_beams=1)
    tokens = output[:, inputs["input_ids"].shape[1]:]
    answer, = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    ranking, rewards = parse_ranking(answer, len(paths))
    return {"id": row["id"], "ranking": ranking, "rewards": rewards}


def load_model(model_dir, device, threads):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model, info = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, output_loading_info=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa", device_map={"": device},
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"Checkpoint {key}: {info[key]}")
    model.generation_config.update(do_sample=False, temperature=1.0, top_k=50, top_p=1.0)
    return model.eval(), processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Local reward checkpoint directory")
    parser.add_argument("--input", required=True, type=Path, help="JSON array of products")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file for rankings and rewards")
    parser.add_argument("--image-root", type=Path, help="Base directory for images")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=12, help="CPU inference threads")
    parser.add_argument("--limit", type=int, help="Number of products to process")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Thread and product counts must be positive")
    if args.output.exists():
        parser.error(f"Output file already exists: {args.output}")

    try:
        rows = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a non-empty JSON array")
        rows = rows[:args.limit]
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError(f"Missing id at index {index}")
            paths, _ = prepare_record(row, args.input.parent, args.image_root)
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Image not found: {path}")

        model, processor = load_model(args.model_dir, args.device, args.threads)
        results = []
        for i, row in enumerate(rows, 1):
            result = rank_record(model, processor, row, args.input.parent, args.image_root)
            results.append(result)
            print(f"{i}/{len(rows)}  {result['ranking']}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
