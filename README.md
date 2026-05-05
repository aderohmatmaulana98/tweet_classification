# 🐦 BERTweet Classification System

This repository contains a production-ready pipeline for classifying tweets into 6 specific categories using the **BERTweet** architecture. It is optimized for local training on consumer-grade GPUs (e.g., NVIDIA RTX 3050 6GB) with advanced techniques for handling class imbalance and memory constraints.

## 🚀 Model Overview
- **Base Model**: `vinai/bertweet-base` (RoBERTa-based, trained on 850M English tweets).
- **Task**: Multi-class Sequence Classification.
- **Classes**: 
  - `arts_&_culture`
  - `business_&_entrepreneurs`
  - `pop_culture`
  - `daily_life`
  - `sports_&_gaming`
  - `science_&_technology`

## 🛠️ Technical Features
- **Mixed Precision Training (FP16)**: Reduces VRAM usage by ~50% and speeds up training using `torch.amp`.
- **Gradient Accumulation**: Enables effective larger batch sizes (e.g., 32) on limited VRAM (4GB-6GB).
- **Inverse Frequency Class Weighting**: Combats dataset imbalance by penalizing errors on minority classes more heavily.
- **Early Stopping**: Monitors Validation F1-Macro to prevent overfitting.
- **Custom Tokenization**: Utilizes the specialized BERTweet tokenizer with `normalization=True` for handling tweet-specific artifacts (emojis, @users, URLs).

## 📁 Project Structure
- `config.py`: Centralized hyperparameters and path configurations.
- `dataset_loader.py`: Custom PyTorch Dataset handling newline-delimited JSON and tokenization logic.
- `train.py`: Main training loop with evaluation and checkpoint saving.
- `inference.py`: Production script for real-time predictions with probability mapping.
- `requirements.txt`: Full dependency list with CUDA-optimized PyTorch.

## ⚙️ Setup & Installation
1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd tweet_classification
   ```

2. **Setup Virtual Environment**:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏋️ Training the Model
Adjust hyperparameters in `config.py` if needed, then run:
```bash
python train.py
```
The script will save the best-performing model based on **F1-Macro Score** to `output/best_model/`.

## 🔮 Inference
You can use the model for real-time predictions in two ways:

### 1. CLI Argument
```bash
python inference.py "I can't believe the comeback in the Lakers game tonight!"
```

### 2. Interactive Mode
Simply run without arguments to enter an interactive loop:
```bash
python inference.py
```

## 📊 Latest Performance Metrics
- **Test Accuracy**: ~90.39%
- **F1-Macro**: ~0.8140
- **Best Performance**: Sports & Gaming (F1 ~0.96)

## 📝 License
This project is for educational and research purposes.
