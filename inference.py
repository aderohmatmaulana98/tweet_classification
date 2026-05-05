"""
BERTweet Tweet Classification — Inference Script
================================================
Usage:
    python inference.py "Masukan tweet di sini"
    Atau jalankan tanpa argumen untuk mode interaktif.
"""

import os
import sys
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import config

class TweetClassifier:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path or config.BEST_MODEL_DIR
        
        if not os.path.exists(self.model_path):
            print(f"❌ Error: Model tidak ditemukan di {self.model_path}")
            sys.exit(1)
            
        print(f"📦 Loading model from: {self.model_path}")
        # Gunakan tokenizer asli dari internet agar identik dengan saat training
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path, use_safetensors=True)
        self.model.to(self.device)
        self.model.eval()
        
        self.id2label = config.ID2LABEL
        print(f"✅ Model ready with {len(self.id2label)} labels!")

    def predict(self, text):
        inputs = self.tokenizer(
            text,
            max_length=config.MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            
        conf, pred_id = torch.max(probs, dim=-1)
        label = self.id2label[pred_id.item()]
        
        return label, conf.item(), probs.cpu().numpy()[0]

def print_result(text, label, confidence, all_probs):
    print("-" * 60)
    print(f"📝 Tweet: {text}")
    print("-" * 60)
    
    colors = {
        "sports_&_gaming": "\033[94m",
        "pop_culture": "\033[95m",
        "business_&_entrepreneurs": "\033[92m",
        "arts_&_culture": "\033[93m",
        "science_&_technology": "\033[96m",
        "daily_life": "\033[97m"
    }
    reset = "\033[0m"
    color = colors.get(label, reset)
    
    print(f"🎯 Prediksi: {color}{label.upper()}{reset}")
    print(f"🔥 Confidence: {confidence*100:.2f}%")
    print("\n📊 Detail Probabilitas:")
    for i in range(len(all_probs)):
        l = config.ID2LABEL[i]
        p = all_probs[i]
        bar = "█" * int(p * 20)
        print(f"   {l:25s} | {bar:20s} {p*100:5.2f}%")
    print("-" * 60 + "\n")

def main():
    classifier = TweetClassifier()
    
    # Cek jika ada argumen command line
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, conf, all_probs = classifier.predict(text)
        print_result(text, label, conf, all_probs)
    else:
        # Mode Interaktif
        print("💡 Mode Interaktif: Masukkan tweet Anda (ketik 'exit' atau 'q' untuk keluar)")
        while True:
            try:
                text = input("👉 Tweet: ")
                if text.lower() in ['exit', 'q', 'quit']:
                    break
                if not text.strip():
                    continue
                    
                label, conf, all_probs = classifier.predict(text)
                print_result(text, label, conf, all_probs)
            except KeyboardInterrupt:
                break
        print("\n👋 Sampai jumpa!")

if __name__ == "__main__":
    main()
