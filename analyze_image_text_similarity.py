import argparse
import csv
import json
import os
from collections import defaultdict

DEFAULT_IMAGE_DIR = "/data/lyx/C4MMD-main/data/image"
DEFAULT_TRAIN_DATA = "/data/lyx/C4MMD-main/data/train_data.json"
DEFAULT_VAL_DATA = "/data/lyx/C4MMD-main/data/val_data.json"
DEFAULT_TEST_DATA = "/data/lyx/C4MMD-main/data/test_data.json"
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"

IMAGE_NAME_KEYS = ("\ufeffimages_name", "images_name", "image_name", "image")
LABEL_KEYS = ("metaphor occurrence", "metaphor occurance", "metaphor_occurrence")


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def first_existing(record, keys):
    for key in keys:
        if key in record:
            return record[key]
    raise KeyError(f"None of these keys exist in sample: {keys}")


def load_samples(data_paths):
    samples = []
    for split_name, path in data_paths.items():
        if not path:
            continue
        records = load_json(path)
        for local_idx, record in enumerate(records):
            item = dict(record)
            item["_split"] = split_name
            item["_local_idx"] = local_idx
            samples.append(item)
    return samples


class ImageTextSimilarityDataset:
    """
    Follow train.py's dataset reading convention:
    image = sample['\\ufeffimages_name'], text = sample['text'],
    label = int(sample['metaphor occurrence']), image path = image_dir / image.
    """

    def __init__(self, samples, image_dir):
        self.samples = samples
        self.image_dir = image_dir

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_name = first_existing(sample, IMAGE_NAME_KEYS)
        image_path = os.path.join(self.image_dir, image_name)

        return {
            "sample_id": idx,
            "split": sample["_split"],
            "local_idx": sample["_local_idx"],
            "image_name": image_name,
            "image_path": image_path,
            "text": sample["text"],
            "label": int(first_existing(sample, LABEL_KEYS)),
        }


class CLIPCollator:
    def __init__(self, processor, max_text_length):
        self.processor = processor
        self.max_text_length = max_text_length

    def __call__(self, batch):
        from PIL import Image

        valid_items = []
        images = []
        texts = []

        for item in batch:
            try:
                image = Image.open(item["image_path"]).convert("RGB")
            except Exception as exc:
                print(f"Skip unreadable image: {item['image_path']} ({exc})")
                continue

            valid_items.append(item)
            images.append(image)
            texts.append(item["text"])

        if not valid_items:
            return None

        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )

        return {
            "inputs": inputs,
            "metadata": valid_items,
        }


def auto_device():
    try:
        import torch
    except ModuleNotFoundError:
        return "cpu"

    return "cuda" if torch.cuda.is_available() else "cpu"


def summarize(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }

    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def cohens_d(values_0, values_1):
    import numpy as np

    values_0 = np.asarray(values_0, dtype=np.float64)
    values_1 = np.asarray(values_1, dtype=np.float64)
    if values_0.size < 2 or values_1.size < 2:
        return None

    var_0 = values_0.var(ddof=1)
    var_1 = values_1.var(ddof=1)
    pooled = np.sqrt(((values_0.size - 1) * var_0 + (values_1.size - 1) * var_1) / (values_0.size + values_1.size - 2))
    if pooled == 0:
        return 0.0
    return float((values_1.mean() - values_0.mean()) / pooled)


def write_csv(records, path):
    fieldnames = [
        "sample_id",
        "split",
        "local_idx",
        "label",
        "similarity",
        "image_name",
        "image_path",
        "text",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def plot_similarity(values_by_label, output_path):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np

    label0 = np.asarray(values_by_label[0], dtype=np.float64)
    label1 = np.asarray(values_by_label[1], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if label0.size > 0:
        axes[0].hist(label0, bins=40, alpha=0.6, density=True, label="metaphor occurrence = 0", color="#4C72B0")
    if label1.size > 0:
        axes[0].hist(label1, bins=40, alpha=0.6, density=True, label="metaphor occurrence = 1", color="#DD8452")
    axes[0].set_title("Image-text semantic similarity distribution")
    axes[0].set_xlabel("Cosine similarity")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    box_values = []
    box_labels = []
    if label0.size > 0:
        box_values.append(label0)
        box_labels.append("0")
    if label1.size > 0:
        box_values.append(label1)
        box_labels.append("1")
    if box_values:
        axes[1].boxplot(box_values, labels=box_labels, showmeans=True)
    axes[1].set_title("Similarity by label")
    axes[1].set_xlabel("metaphor occurrence")
    axes[1].set_ylabel("Cosine similarity")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute CLIP image-text semantic similarity for metaphor occurrence 0/1 samples and plot the difference."
    )
    parser.add_argument("--train-data", default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--val-data", default=DEFAULT_VAL_DATA)
    parser.add_argument("--test-data", default=DEFAULT_TEST_DATA)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--output-dir", default="image_text_similarity_analysis")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=auto_device())
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import ImageFile
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import CLIPModel, CLIPProcessor

    os.makedirs(args.output_dir, exist_ok=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    data_paths = {
        "train": args.train_data,
        "val": args.val_data,
        "test": args.test_data,
    }
    samples = load_samples(data_paths)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    processor = CLIPProcessor.from_pretrained(args.clip_model)
    model = CLIPModel.from_pretrained(args.clip_model).to(args.device).eval()
    max_text_length = getattr(model.config.text_config, "max_position_embeddings", 77)

    dataset = ImageTextSimilarityDataset(samples, args.image_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=CLIPCollator(processor, max_text_length=max_text_length),
    )

    records = []
    values_by_label = defaultdict(list)

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Computing image-text similarity"):
            if batch is None:
                continue

            inputs = {key: value.to(args.device) for key, value in batch["inputs"].items()}
            outputs = model(**inputs)
            image_features = F.normalize(outputs.image_embeds, p=2, dim=-1)
            text_features = F.normalize(outputs.text_embeds, p=2, dim=-1)
            similarities = (image_features * text_features).sum(dim=-1).detach().cpu().numpy()

            for item, similarity in zip(batch["metadata"], similarities):
                label = int(item["label"])
                record = {
                    "sample_id": item["sample_id"],
                    "split": item["split"],
                    "local_idx": item["local_idx"],
                    "label": label,
                    "similarity": float(similarity),
                    "image_name": item["image_name"],
                    "image_path": item["image_path"],
                    "text": item["text"],
                }
                records.append(record)
                if label in (0, 1):
                    values_by_label[label].append(float(similarity))

    summary = {
        "num_samples_loaded": len(samples),
        "num_samples_scored": len(records),
        "image_dir": args.image_dir,
        "clip_model": args.clip_model,
        "label_0": summarize(values_by_label[0]),
        "label_1": summarize(values_by_label[1]),
        "mean_difference_label1_minus_label0": (
            float(np.mean(values_by_label[1]) - np.mean(values_by_label[0]))
            if values_by_label[0] and values_by_label[1]
            else None
        ),
        "cohens_d_label1_minus_label0": cohens_d(values_by_label[0], values_by_label[1]),
    }

    write_csv(records, os.path.join(args.output_dir, "image_text_similarity_scores.csv"))
    with open(os.path.join(args.output_dir, "image_text_similarity_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    plot_similarity(values_by_label, os.path.join(args.output_dir, "image_text_similarity_distribution.png"))

    print("Analysis finished.")
    print(f"Output directory: {args.output_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
