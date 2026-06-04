import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoTokenizer, ViTFeatureExtractor, ViTModel, XLMRobertaModel


ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_LANGUAGE_MODEL = "/data/yxl/model/xlm-roberta-base/models--xlm-roberta-base/snapshots/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
DEFAULT_VISION_MODEL = "/data/yxl/model/vit-base-patch16-224"
DEFAULT_IMAGE_DIR = "/data/yxl/C4MMD-main/data/image"
DEFAULT_TRAIN_DATA = "/data/yxl/C4MMD-main/data/train_data.json"
DEFAULT_VAL_DATA = "/data/yxl/C4MMD-main/data/val_data.json"
DEFAULT_TEST_DATA = "/data/yxl/C4MMD-main/data/test_data.json"
DEFAULT_CHECKPOINT = "trained_models/C4MMD.pth"


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


class AnalysisDataset(Dataset):
    """
    Reuse train.py's sample reading logic to load text/image pairs and labels.
    """

    def __init__(self, samples, tokenizer, image_dir):
        self.samples = samples
        self.tokenizer = tokenizer
        self.image_dir = image_dir

    def __len__(self):
        return len(self.samples)

    def convert_str_to_ids(self, description, head_space=True, max_id_num=100):
        inputs = []
        for i, token in enumerate(description.split()):
            token = token if i == 0 and not head_space else " " + token
            tokenized_token = self.tokenizer(token, add_special_tokens=False)
            inputs += tokenized_token["input_ids"]

        return inputs[:max_id_num]

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        image_name = sample["\ufeffimages_name"]
        label = int(sample["metaphor occurrence"])

        text_inputs = self.convert_str_to_ids(text, max_id_num=100)
        text_inputs = [self.tokenizer.cls_token_id] + text_inputs + [self.tokenizer.sep_token_id]
        attention_mask = [1] * len(text_inputs)
        image_path = os.path.join(self.image_dir, image_name)

        return {
            "sample_id": idx,
            "split": sample["_split"],
            "text": text,
            "image_path": image_path,
            "input_ids": text_inputs,
            "attention_mask": attention_mask,
            "label": label,
        }


class AnalysisCollator(object):
    def __init__(self, tokenizer, vision_model):
        self.tokenizer = tokenizer
        self.transform_vit = ViTFeatureExtractor.from_pretrained(vision_model)
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, batch):
        max_text_length = max(len(item["input_ids"]) for item in batch)

        input_ids = []
        attention_mask = []
        image_vit = []
        labels = []
        sample_ids = []
        splits = []
        texts = []
        image_paths = []

        for item in batch:
            padded_input = item["input_ids"] + [self.pad_token_id] * (max_text_length - len(item["input_ids"]))
            padded_attention = item["attention_mask"] + [0] * (max_text_length - len(item["attention_mask"]))

            image = Image.open(item["image_path"]).convert("RGB")
            vit_tensor = self.transform_vit(image, return_tensors="pt")["pixel_values"].squeeze(0)

            input_ids.append(padded_input)
            attention_mask.append(padded_attention)
            image_vit.append(vit_tensor)
            labels.append(item["label"])
            sample_ids.append(item["sample_id"])
            splits.append(item["split"])
            texts.append(item["text"])
            image_paths.append(item["image_path"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "image_vit": torch.stack(image_vit),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_ids": sample_ids,
            "splits": splits,
            "texts": texts,
            "image_paths": image_paths,
        }


def load_samples(data_paths):
    samples = []
    for split_name, path in data_paths.items():
        records = load_json(path)
        for record in records:
            item = dict(record)
            item["_split"] = split_name
            samples.append(item)
    return samples


def auto_device():
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 3:
            return "cuda:3"
        return "cuda:0"
    return "cpu"


def build_valid_token_mask(input_ids, attention_mask, tokenizer):
    valid_mask = attention_mask.bool()
    special_ids = {
        tokenizer.pad_token_id,
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
    }

    for special_id in special_ids:
        if special_id is not None:
            valid_mask = valid_mask & (input_ids != special_id)

    return valid_mask


def compute_cross_modal_terms(token_embeddings, image_regions, support_alpha, support_beta, score_eps, region_mask=None):
    """
    Mirror the formulas in text_encoder.py and expose the raw entropy before |H - mu_H|.
    """

    if region_mask is None:
        region_mask = torch.ones(
            image_regions.size(0),
            image_regions.size(1),
            dtype=torch.bool,
            device=image_regions.device,
        )

    text_norm = F.normalize(token_embeddings, p=2, dim=-1, eps=score_eps)
    image_norm = F.normalize(image_regions, p=2, dim=-1, eps=score_eps)

    cosine_similarity = torch.matmul(text_norm, image_norm.transpose(1, 2))
    valid_region_mask = region_mask.unsqueeze(1)

    masked_cosine = cosine_similarity.masked_fill(~valid_region_mask, -1.0)
    best_similarity, best_region_idx = masked_cosine.max(dim=-1)

    gathered_regions = torch.gather(
        image_norm,
        dim=1,
        index=best_region_idx.unsqueeze(-1).expand(-1, -1, image_norm.size(-1)),
    )

    shift_score = 1 - F.cosine_similarity(text_norm, gathered_regions, dim=-1, eps=score_eps)

    similarity_01 = (cosine_similarity + 1.0) * 0.5
    masked_similarity_01 = similarity_01.masked_fill(~valid_region_mask, 0.0)

    region_count = region_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(token_embeddings.dtype)
    region_count = region_count.expand(-1, token_embeddings.size(1))

    max_similarity = ((best_similarity + 1.0) * 0.5).clamp(min=0.0, max=1.0)
    mean_similarity = masked_similarity_01.sum(dim=-1) / region_count

    support_score = 1 - torch.sigmoid(support_alpha * max_similarity + support_beta * mean_similarity)

    positive_similarity = masked_similarity_01 + valid_region_mask.to(masked_similarity_01.dtype) * score_eps
    probability = positive_similarity / positive_similarity.sum(dim=-1, keepdim=True).clamp(min=score_eps)

    entropy = -(probability * probability.clamp(min=score_eps).log()).sum(dim=-1)
    normalized_entropy = torch.zeros_like(entropy)

    valid_entropy = region_count > 1
    entropy_denominator = torch.log(region_count.clamp(min=2.0))
    normalized_entropy = torch.where(valid_entropy, entropy / entropy_denominator, normalized_entropy)

    return shift_score, support_score, normalized_entropy


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "p25": None,
            "p75": None,
        }

    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
    }


def plot_distribution_grid(metric_dict, save_path, title_prefix):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metric_order = ["shift", "support", "entropy"]

    for ax, metric_name in zip(axes, metric_order):
        negative_values = np.asarray(metric_dict[metric_name]["negative"], dtype=np.float64)
        positive_values = np.asarray(metric_dict[metric_name]["positive"], dtype=np.float64)

        if negative_values.size > 0:
            ax.hist(negative_values, bins=50, alpha=0.55, density=True, label="Negative", color="#4C72B0")
        if positive_values.size > 0:
            ax.hist(positive_values, bins=50, alpha=0.55, density=True, label="Positive", color="#DD8452")

        ax.set_title(f"{title_prefix} {metric_name}")
        ax.set_xlabel(metric_name)
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_sample_csv(sample_records, save_path):
    fieldnames = [
        "sample_id",
        "split",
        "label",
        "image_path",
        "text",
        "num_valid_tokens",
        "shift_mean",
        "shift_max",
        "support_mean",
        "support_max",
        "entropy_mean",
        "entropy_max",
    ]

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample_records:
            writer.writerow(row)


def load_checkpoint_weights(checkpoint_path, text_model, vit_model):
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return False

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    if not isinstance(checkpoint, dict):
        return False

    text_state = {}
    vit_state = {}

    for key, value in checkpoint.items():
        if key.startswith("text_encoder.encoder."):
            text_state[key[len("text_encoder.encoder."):]] = value
        elif key.startswith("vision_encoder.vit."):
            vit_state[key[len("vision_encoder.vit."):]] = value

    if text_state:
        text_model.load_state_dict(text_state, strict=False)
    if vit_state:
        vit_model.load_state_dict(vit_state, strict=False)

    return bool(text_state or vit_state)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze I_shift / I_support / I_entropy distributions for positive and negative samples."
    )
    parser.add_argument("--train-data", default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--val-data", default=DEFAULT_VAL_DATA)
    parser.add_argument("--test-data", default=DEFAULT_TEST_DATA)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--language-model", default=DEFAULT_LANGUAGE_MODEL)
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", default="incongruity_score_analysis")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=auto_device())
    parser.add_argument("--support-alpha", type=float, default=6.0)
    parser.add_argument("--support-beta", type=float, default=2.0)
    parser.add_argument("--score-eps", type=float, default=1e-8)
    parser.add_argument(
        "--normal-entropy-mean",
        type=float,
        default=None,
        help="If omitted, estimate mu_H from all negative-sample valid tokens in the analyzed dataset.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for quick analysis/debugging.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.language_model)
    processor = ViTFeatureExtractor.from_pretrained(args.vision_model)
    del processor

    data_paths = {
        "train": args.train_data,
        "val": args.val_data,
        "test": args.test_data,
    }
    samples = load_samples(data_paths)

    if args.max_samples is not None:
        samples = samples[:args.max_samples]

    dataset = AnalysisDataset(samples, tokenizer, args.image_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=AnalysisCollator(tokenizer, args.vision_model),
    )

    text_model = XLMRobertaModel.from_pretrained(args.language_model)
    vit_model = ViTModel.from_pretrained(args.vision_model)

    checkpoint_loaded = load_checkpoint_weights(args.checkpoint, text_model, vit_model)

    text_model.to(args.device).eval()
    vit_model.to(args.device).eval()

    sample_cache = []
    negative_entropy_tokens = []

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Scoring samples"):
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            image_vit = batch["image_vit"].to(args.device)
            labels = batch["labels"].cpu().numpy()

            token_embeddings = text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state

            image_regions = vit_model(pixel_values=image_vit).last_hidden_state[:, 1:, :]
            region_mask = torch.ones(
                image_regions.size(0),
                image_regions.size(1),
                dtype=torch.bool,
                device=image_regions.device,
            )

            shift_score, support_score, normalized_entropy = compute_cross_modal_terms(
                token_embeddings=token_embeddings,
                image_regions=image_regions,
                support_alpha=args.support_alpha,
                support_beta=args.support_beta,
                score_eps=args.score_eps,
                region_mask=region_mask,
            )

            valid_token_mask = build_valid_token_mask(input_ids, attention_mask, tokenizer).cpu().numpy()
            shift_score = shift_score.cpu().numpy()
            support_score = support_score.cpu().numpy()
            normalized_entropy = normalized_entropy.cpu().numpy()

            for i, label in enumerate(labels):
                token_mask = valid_token_mask[i]
                token_shift = shift_score[i][token_mask].astype(np.float64)
                token_support = support_score[i][token_mask].astype(np.float64)
                token_entropy_norm = normalized_entropy[i][token_mask].astype(np.float64)

                if token_shift.size == 0:
                    continue

                if int(label) == 0:
                    negative_entropy_tokens.extend(token_entropy_norm.tolist())

                sample_cache.append(
                    {
                        "sample_id": batch["sample_ids"][i],
                        "split": batch["splits"][i],
                        "label": int(label),
                        "text": batch["texts"][i],
                        "image_path": batch["image_paths"][i],
                        "shift_tokens": token_shift,
                        "support_tokens": token_support,
                        "entropy_norm_tokens": token_entropy_norm,
                    }
                )

    if args.normal_entropy_mean is not None:
        mu_h = float(args.normal_entropy_mean)
    else:
        if not negative_entropy_tokens:
            raise RuntimeError("Cannot estimate mu_H because no negative-sample valid tokens were found.")
        mu_h = float(np.mean(np.asarray(negative_entropy_tokens, dtype=np.float64)))

    token_level = {
        "shift": {"negative": [], "positive": []},
        "support": {"negative": [], "positive": []},
        "entropy": {"negative": [], "positive": []},
    }
    sample_level = {
        "shift": {"negative": [], "positive": []},
        "support": {"negative": [], "positive": []},
        "entropy": {"negative": [], "positive": []},
    }
    sample_records = []

    for sample in sample_cache:
        label_name = "positive" if sample["label"] == 1 else "negative"
        entropy_tokens = np.abs(sample["entropy_norm_tokens"] - mu_h)

        token_level["shift"][label_name].extend(sample["shift_tokens"].tolist())
        token_level["support"][label_name].extend(sample["support_tokens"].tolist())
        token_level["entropy"][label_name].extend(entropy_tokens.tolist())

        shift_mean = float(np.mean(sample["shift_tokens"]))
        support_mean = float(np.mean(sample["support_tokens"]))
        entropy_mean = float(np.mean(entropy_tokens))
        shift_max = float(np.max(sample["shift_tokens"]))
        support_max = float(np.max(sample["support_tokens"]))
        entropy_max = float(np.max(entropy_tokens))

        sample_level["shift"][label_name].append(shift_mean)
        sample_level["support"][label_name].append(support_mean)
        sample_level["entropy"][label_name].append(entropy_mean)

        sample_records.append(
            {
                "sample_id": sample["sample_id"],
                "split": sample["split"],
                "label": sample["label"],
                "image_path": sample["image_path"],
                "text": sample["text"],
                "num_valid_tokens": int(sample["shift_tokens"].size),
                "shift_mean": shift_mean,
                "shift_max": shift_max,
                "support_mean": support_mean,
                "support_max": support_max,
                "entropy_mean": entropy_mean,
                "entropy_max": entropy_max,
            }
        )

    summary = {
        "num_samples": len(sample_cache),
        "checkpoint_loaded": checkpoint_loaded,
        "checkpoint_path": args.checkpoint if checkpoint_loaded else None,
        "normal_entropy_mean_used": mu_h,
        "token_level": {
            metric: {
                "negative": summarize(values["negative"]),
                "positive": summarize(values["positive"]),
            }
            for metric, values in token_level.items()
        },
        "sample_level_mean": {
            metric: {
                "negative": summarize(values["negative"]),
                "positive": summarize(values["positive"]),
            }
            for metric, values in sample_level.items()
        },
    }

    write_sample_csv(sample_records, os.path.join(args.output_dir, "sample_score_summary.csv"))

    with open(os.path.join(args.output_dir, "score_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_distribution_grid(
        metric_dict=token_level,
        save_path=os.path.join(args.output_dir, "token_level_score_distributions.png"),
        title_prefix="Token-level",
    )
    plot_distribution_grid(
        metric_dict=sample_level,
        save_path=os.path.join(args.output_dir, "sample_level_mean_distributions.png"),
        title_prefix="Sample-level mean",
    )

    print("Analysis finished.")
    print(f"Output directory: {args.output_dir}")
    print(f"mu_H used for I_entropy: {mu_h:.6f}")
    print(f"Checkpoint loaded: {checkpoint_loaded}")


if __name__ == "__main__":
    main()
