import argparse
import json
import os

import torch
from PIL import Image, ImageFile
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor


ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_CAPTION_MODEL = "/data/lyx/model/blip-image-captioning-large"
DEFAULT_IMAGE_DIR = "/data/lyx/C4MMD-main/data/image"
DEFAULT_TRAIN_DATA = "/data/lyx/C4MMD-main/data/train_data.json"
DEFAULT_VAL_DATA = "/data/lyx/C4MMD-main/data/val_data.json"
DEFAULT_TEST_DATA = "/data/lyx/C4MMD-main/data/test_data.json"
DEFAULT_OUTPUT = "/data/lyx/C4MMD-main/data/blip_caption_cache.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cache(path):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(path, cache):
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def collect_image_names(data_paths):
    image_names = []
    seen = set()
    for path in data_paths:
        for item in load_json(path):
            image_name = item["\ufeffimages_name"]
            if image_name not in seen:
                seen.add(image_name)
                image_names.append(image_name)
    return image_names


def load_caption_model(model_path):
    model = BlipForConditionalGeneration.from_pretrained(model_path)
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model.eval()


def generate_caption(model, processor, image_path, max_new_tokens):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    first_device = next(model.parameters()).device
    inputs = inputs.to(first_device)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    caption = processor.decode(
        generated_ids[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return " ".join(caption.strip().split())


def parse_args():
    parser = argparse.ArgumentParser(description="Build BLIP image caption cache for concept-aware training.")
    parser.add_argument("--model-path", default=DEFAULT_CAPTION_MODEL)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--train-data", default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--val-data", default=DEFAULT_VAL_DATA)
    parser.add_argument("--test-data", default=DEFAULT_TEST_DATA)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cache = load_cache(args.output)
    image_names = collect_image_names([args.train_data, args.val_data, args.test_data])
    if args.limit is not None:
        image_names = image_names[:args.limit]

    model = load_caption_model(args.model_path)
    processor = BlipProcessor.from_pretrained(args.model_path)

    updated = 0
    for image_name in tqdm(image_names, desc="Generating BLIP captions"):
        if image_name in cache and cache[image_name]:
            continue

        image_path = os.path.join(args.image_dir, image_name)
        try:
            cache[image_name] = generate_caption(model, processor, image_path, args.max_new_tokens)
        except Exception as exc:
            cache[image_name] = ""
            print(f"[WARN] Failed to caption {image_name}: {exc}")

        updated += 1
        if updated % args.save_every == 0:
            save_cache(args.output, cache)

    save_cache(args.output, cache)
    print(f"Caption cache saved to {args.output}. Total images: {len(cache)}")


if __name__ == "__main__":
    main()
