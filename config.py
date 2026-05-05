"""
Configuration for BERTweet Tweet Classification
Optimized for 4GB VRAM GPU
"""

import os

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_PATH = os.path.join(DATASET_DIR, "train.json")
TEST_PATH = os.path.join(DATASET_DIR, "test.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best_model")

# ============================================================
# Model
# ============================================================
MODEL_NAME = "vinai/bertweet-base"
NUM_LABELS = 6

# Label mapping
LABEL2ID = {
    "arts_&_culture": 0,
    "business_&_entrepreneurs": 1,
    "pop_culture": 2,
    "daily_life": 3,
    "sports_&_gaming": 4,
    "science_&_technology": 5,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ============================================================
# Training Hyperparameters (Optimized for 4GB VRAM)
# ============================================================
MAX_LENGTH = 128              # BERTweet max is 128 tokens (tweet-length)
BATCH_SIZE = 8                # Small batch for 4GB VRAM
GRADIENT_ACCUMULATION = 4     # Effective batch = 8 * 4 = 32
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.1
EPOCHS = 15
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
OVERSAMPLE = True             # Balance classes by oversampling minority classes

# ============================================================
# Optimization for Low VRAM
# ============================================================
USE_FP16 = True               # Mixed precision — saves ~50% VRAM
PIN_MEMORY = True
NUM_WORKERS = 2

# ============================================================
# Early Stopping
# ============================================================
PATIENCE = 5                  # Stop if no improvement for 5 epochs

# ============================================================
# Seed
# ============================================================
SEED = 42
