"""Write a local one-item CoDiA input from user-provided images and a product title."""
import argparse
import json
from pathlib import Path

from PIL import Image


def image_size(path):
    with Image.open(path) as image:
        image.load()
        return image.size


def make_record(image, title, reference=None):
    title = title.strip()
    if not title:
        raise ValueError("Provide a non-empty product title")
    image = image.expanduser().resolve(strict=True)
    reference = reference.expanduser().resolve(strict=True) if reference else image
    size = image_size(image)
    width, height = image_size(reference) if reference != image else size

    return {
        "id": "single",
        "f_path": str(reference),
        "f_path_trans": str(image),
        "f_path_siglip": str(image),
        "f_path_white": "",
        "f_ocr_path": str(image),
        "ref_exps": [],
        "width": width,
        "height": height,
        "caption": "",
        "url": "",
        "cid3_english_name": "",
        "sku_title_cn": title,
        "gt_title_cn": title,
        "word_list": "",
        "max_ratio": 1.0,
        "ocr_pos": [],
        "text_on_img": [],
        "prompt": title,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Condition image")
    parser.add_argument("--title", required=True, help="Product name or description used by the AR model")
    parser.add_argument("--reference", type=Path, help="Optional comparison image")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file on the data disk")
    args = parser.parse_args()
    try:
        record = make_record(args.image, args.title, args.reference)
        target = args.output.expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as handle:
            json.dump([record], handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Input written to {target}")


if __name__ == "__main__":
    main()
