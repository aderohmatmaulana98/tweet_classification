import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
import config
from dataset_loader import TweetDataset, compute_class_weights
from sklearn.metrics import classification_report

def verify():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = config.BEST_MODEL_DIR
    
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, normalization=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    print("Loading test dataset...")
    test_dataset = TweetDataset(config.TEST_PATH, tokenizer, config.LABEL2ID, config.MAX_LENGTH)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    all_preds = []
    all_labels = []
    
    print("Evaluating...")
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
    target_names = [config.ID2LABEL[i] for i in range(config.NUM_LABELS)]
    print("\nClassification Report on Test Set:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

if __name__ == "__main__":
    verify()
