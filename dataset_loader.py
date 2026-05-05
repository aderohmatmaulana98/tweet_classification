import json
import torch
import random
from torch.utils.data import Dataset


def clean_text(text):
    """
    Normalizes tweet text to match BERTweet's expected format.
    """
    # Replace custom placeholders with BERTweet standard tokens
    text = text.replace("{{USERNAME}}", "@USER")
    text = text.replace("{{URL}}", "HTTPURL")
    
    # Remove extra whitespaces
    text = " ".join(text.split())
    return text


class TweetDataset(Dataset):
    """Custom Dataset for loading tweet classification data."""

    def __init__(self, file_path, tokenizer, label2id, max_length=128, oversample=False):
        """
        Args:
            file_path: Path to JSON file
            tokenizer: HuggingFace tokenizer
            label2id: Dict mapping label_name -> label_id
            max_length: Max token length
            oversample: Whether to balance classes by oversampling minority classes
        """
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        
        raw_data = self._load_data(file_path)
        
        if oversample:
            self.data = self._balance_data(raw_data)
        else:
            self.data = raw_data

    def _load_data(self, file_path):
        """Load data from JSON file with concatenated JSON objects."""
        data = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Split by "}\n{" and fix the braces
            parts = content.strip().split("}\n{")
            for i, part in enumerate(parts):
                obj_str = part.strip()
                if not obj_str.startswith("{"):
                    obj_str = "{" + obj_str
                if not obj_str.endswith("}"):
                    obj_str = obj_str + "}"
                
                try:
                    obj = json.loads(obj_str)
                    obj["text"] = clean_text(obj["text"])
                    data.append(obj)
                except json.JSONDecodeError as e:
                    print(f"Error parsing object {i}: {e}")
                    continue
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            
        return data

    def _balance_data(self, data):
        """Oversample minority classes to match the majority class size."""
        label_to_samples = {}
        for item in data:
            label = item["label_name"]
            if label not in label_to_samples:
                label_to_samples[label] = []
            label_to_samples[label].append(item)
            
        counts = {label: len(samples) for label, samples in label_to_samples.items()}
        max_count = max(counts.values())
        
        balanced_data = []
        print("\nBalancing Data (Oversampling):")
        for label, samples in label_to_samples.items():
            # Calculate how many times to repeat samples
            multiplier = max_count // len(samples)
            remainder = max_count % len(samples)
            
            oversampled_samples = samples * multiplier + random.sample(samples, remainder)
            balanced_data.extend(oversampled_samples)
            print(f"   {label:25s}: {len(samples):4d} -> {len(oversampled_samples):4d}")
            
        random.shuffle(balanced_data)
        return balanced_data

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
    Computes inverse frequency weights for each class.
    Weight = Total Samples / (Num Classes * Num Samples in Class)
    """
    label_counts = {label_name: 0 for label_name in label2id.keys()}
    
    # Use the same loading logic
    data = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        parts = content.strip().split("}\n{")
        for part in parts:
            obj_str = part.strip()
            if not obj_str.startswith("{"): obj_str = "{" + obj_str
            if not obj_str.endswith("}"): obj_str = obj_str + "}"
            
            try:
                obj = json.loads(obj_str)
                label_counts[obj["label_name"]] += 1
                data.append(obj)
            except:
                continue
    except Exception as e:
        print(f"Error computing weights: {e}")

    total_samples = len(data)
    num_classes = len(label2id)
    
    weights = []
    for label_name, label_id in sorted(label2id.items(), key=lambda x: x[1]):
        count = label_counts.get(label_name, 0)
        if count > 0:
            # Standard inverse frequency weighting
            weight = total_samples / (num_classes * count)
        else:
            weight = 1.0
        weights.append(weight)
        
    print("\nComputed Class Weights:")
    for label_name, weight in zip(label2id.keys(), weights):
        print(f"   {label_name:25s}: {weight:.4f}")
        
    return torch.tensor(weights, dtype=torch.float).to(device)
