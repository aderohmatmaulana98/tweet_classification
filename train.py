"""
BERTweet Tweet Classification — Training Script
================================================
Optimized for 4GB VRAM GPU with:
  - Mixed Precision (FP16)
  - Gradient Accumulation
  - Small batch size
  - Weighted CrossEntropy for class imbalance
  - Early Stopping
  
Usage:
    python train.py
"""

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

import config
from dataset_loader import TweetDataset, compute_class_weights


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Training Step
# ============================================================
def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    optimizer.zero_grad()

    progress = tqdm(dataloader, desc="  🏋️ Training", leave=False)
    for step, batch in enumerate(progress):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        with autocast(device_type="cuda", enabled=config.USE_FP16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss = loss / config.GRADIENT_ACCUMULATION

        scaler.scale(loss).backward()

        if (step + 1) % config.GRADIENT_ACCUMULATION == 0 or (step + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * config.GRADIENT_ACCUMULATION
        preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        progress.set_postfix({"loss": f"{loss.item() * config.GRADIENT_ACCUMULATION:.4f}"})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, accuracy, f1_macro


# ============================================================
# Evaluation Step
# ============================================================
@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    progress = tqdm(dataloader, desc="  🔍 Evaluating", leave=False)
    for batch in progress:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        with autocast(device_type="cuda", enabled=config.USE_FP16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

        total_loss += loss.item()
        preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, accuracy, f1_macro, all_preds, all_labels


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("🐦 BERTweet Tweet Classification Training")
    print("=" * 60)

    set_seed(config.SEED)

    # ----- Device -----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🖥️  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("⚠️  No GPU found! Training on CPU (will be slow)")
    print(f"📦 Model: {config.MODEL_NAME}")
    print(f"📐 Max Length: {config.MAX_LENGTH}")
    print(f"📦 Batch Size: {config.BATCH_SIZE} × {config.GRADIENT_ACCUMULATION} (accum) = {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION} effective")
    print(f"📈 Learning Rate: {config.LEARNING_RATE}")
    print(f"🔄 Epochs: {config.EPOCHS}")
    print(f"⚡ FP16: {config.USE_FP16}")
    print()

    # ----- Tokenizer -----
    print("📝 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=False)

    # ----- Dataset -----
    print("📂 Loading datasets...")
    train_dataset = TweetDataset(
        config.TRAIN_PATH, tokenizer, config.LABEL2ID, config.MAX_LENGTH, oversample=config.OVERSAMPLE
    )
    test_dataset = TweetDataset(
        config.TEST_PATH, tokenizer, config.LABEL2ID, config.MAX_LENGTH, oversample=False
    )
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Test:  {len(test_dataset)} samples")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )

    # ----- Class Weights -----
    if config.OVERSAMPLE:
        # If we already oversampled, we don't need additional weighting
        class_weights = torch.ones(config.NUM_LABELS).to(device)
    else:
        class_weights = compute_class_weights(config.TRAIN_PATH, config.LABEL2ID, device)

    # ----- Model -----
    print("🧠 Loading BERTweet model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
        use_safetensors=True,
    )
    model.to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable parameters: {param_count:,}")

    # ----- Loss, Optimizer, Scheduler -----
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    total_steps = (len(train_loader) // config.GRADIENT_ACCUMULATION) * config.EPOCHS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = GradScaler("cuda", enabled=config.USE_FP16)

    # ----- Output Dir -----
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.BEST_MODEL_DIR, exist_ok=True)

    # ----- Training Loop -----
    print("\n" + "=" * 60)
    print("🚀 Starting Training")
    print("=" * 60)

    best_f1 = 0.0
    patience_counter = 0
    history = []

    for epoch in range(1, config.EPOCHS + 1):
        epoch_start = time.time()
        print(f"\n📅 Epoch {epoch}/{config.EPOCHS}")
        print("-" * 40)

        # Train
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, device
        )

        # Evaluate
        test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(
            model, test_loader, criterion, device
        )

        epoch_time = time.time() - epoch_start

        # Log
        print(f"  📉 Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1-macro: {train_f1:.4f}")
        print(f"  📊 Test  Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | F1-macro: {test_f1:.4f}")
        print(f"  ⏱️  Time: {epoch_time:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_f1": test_f1,
        })

        # Save best model
        if test_f1 > best_f1:
            best_f1 = test_f1
            patience_counter = 0
            model.save_pretrained(config.BEST_MODEL_DIR, safe_serialization=True)
            tokenizer.save_pretrained(config.BEST_MODEL_DIR)
            print(f"  ✅ New best model saved! (F1-macro: {best_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  ⏳ No improvement ({patience_counter}/{config.PATIENCE})")

        # Early stopping
        if patience_counter >= config.PATIENCE:
            print(f"\n🛑 Early stopping at epoch {epoch} (no improvement for {config.PATIENCE} epochs)")
            break

        # Free VRAM
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ----- Final Evaluation -----
    print("\n" + "=" * 60)
    print("📋 Final Evaluation on Test Set (Best Model)")
    print("=" * 60)

    # Load best model
    best_model = AutoModelForSequenceClassification.from_pretrained(config.BEST_MODEL_DIR, use_safetensors=True)
    best_model.to(device)

    _, final_acc, final_f1, final_preds, final_labels = evaluate(
        best_model, test_loader, criterion, device
    )

    target_names = [config.ID2LABEL[i] for i in range(config.NUM_LABELS)]

    print(f"\n🎯 Accuracy:  {final_acc:.4f}")
    print(f"🎯 F1-macro:  {final_f1:.4f}")
    print(f"\n📊 Classification Report:\n")
    print(classification_report(final_labels, final_preds, target_names=target_names, digits=4))

    print(f"\n📊 Confusion Matrix:")
    cm = confusion_matrix(final_labels, final_preds)
    # Print header
    header = "              " + "  ".join([f"{name[:8]:>8}" for name in target_names])
    print(header)
    for i, row in enumerate(cm):
        row_str = f"{target_names[i][:14]:14s}" + "  ".join([f"{val:>8d}" for val in row])
        print(row_str)

    # ----- Save History -----
    import json
    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n💾 Training history saved to: {history_path}")

    print(f"\n✅ Best model saved at: {config.BEST_MODEL_DIR}")
    print(f"🏆 Best F1-macro: {best_f1:.4f}")
    print("\n🎉 Training complete!")


if __name__ == "__main__":
    main()
