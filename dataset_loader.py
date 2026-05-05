"""
Dataset class for Tweet Classification
Handles loading JSON data and tokenizing with BERTweet tokenizer
"""

import json
import torch
from torch.utils.data import Dataset


class TweetDataset(Dataset):
    """Custom Dataset for loading tweet classification data."""

    def __init__(self, file_path, tokenizer, label2id, max_length=128):
        """
        Args:
            file_path: Path to JSON file (one JSON object per block)
            tokenizer: HuggingFace tokenizer
            label2id: Dict mapping label_name -> label_id
            max_length: Max token length for tokenizer
        """
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        self.data = self._load_data(file_path)

    def _load_data(self, file_path):
        """Load data from JSON file with one object per block."""
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Split by '}\n{' to handle newline-delimited JSON objects
        for obj_str in content.split("}\n{"):
            obj_str = obj_str.strip()
            if not obj_str.startswith("{"):
                obj_str = "{" + obj_str
            if not obj_str.endswith("}"):
                obj_str = obj_str + "}"
            try:
                obj = json.loads(obj_str)
                data.append(obj)
            except json.JSONDecodeError:
                continue

        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        label = self.label2id[item["label_name"]]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def compute_class_weights(file_path, label2id, device="cpu"):
    """
    Compute inverse-frequency class weights to handle imbalanced dataset.

    Returns:
        torch.Tensor of shape (num_classes,) with class weights
    """
    # Count labels
    label_counts = {label_id: 0 for label_id in label2id.values()}
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    for obj_str in content.split("}\n{"):
        obj_str = obj_str.strip()
        if not obj_str.startswith("{"):
            obj_str = "{" + obj_str
        if not obj_str.endswith("}"):
            obj_str = obj_str + "}"
        try:
            obj = json.loads(obj_str)
            label_id = label2id[obj["label_name"]]
            label_counts[label_id] += 1
        except (json.JSONDecodeError, KeyError):
            continue

    total = sum(label_counts.values())
    num_classes = len(label2id)

    # Inverse frequency weighting: weight = total / (num_classes * count)
    weights = []
    for i in range(num_classes):
        count = label_counts.get(i, 1)
        w = total / (num_classes * count)
        weights.append(w)

    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    print("\n📊 Class Weights (inverse frequency):")
    id2label = {v: k for k, v in label2id.items()}
    for i, w in enumerate(weights):
        print(f"   {id2label[i]:30s} → {w:.4f} (count: {label_counts[i]})")
    print()

    return weights_tensor
