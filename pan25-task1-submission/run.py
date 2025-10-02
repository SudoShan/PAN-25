import json
import sys
import os
import numpy as np
import pandas as pd
import joblib
from transformers import AutoTokenizer, AutoModel
import torch
import spacy
import textstat
from collections import Counter

# Load models and tokenizer
deberta_model_name = "microsoft/deberta-v3-small"
tokenizer = AutoTokenizer.from_pretrained(deberta_model_name)
model = AutoModel.from_pretrained(deberta_model_name)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

lr = joblib.load("model/logistic_regression_model.pkl")
xgb = joblib.load("model/xgboost_model.pkl")

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

# Stylometric feature extraction
function_words = set([
    "the", "and", "but", "or", "because", "as", "if", "when", "than", "although",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "in", "out", "on", "off", "over", "under"
])

def function_word_freq(doc):
    words = [token.text.lower() for token in doc if token.is_alpha]
    return sum(1 for w in words if w in function_words) / len(words) if words else 0

def avg_sentence_length(doc):
    sentences = list(doc.sents)
    return sum(len(sent) for sent in sentences) / len(sentences) if sentences else 0

def passive_voice_ratio(doc):
    return sum(1 for sent in doc.sents if any(t.dep_ == "auxpass" for t in sent)) / len(list(doc.sents)) if list(doc.sents) else 0

def pos_tag_distribution(doc):
    counts = Counter([token.pos_ for token in doc])
    total = sum(counts.values())
    return [
        counts.get("NOUN", 0)/total,
        counts.get("VERB", 0)/total,
        counts.get("ADJ", 0)/total,
        counts.get("ADV", 0)/total
    ] if total else [0, 0, 0, 0]

def extract_features(text):
    doc = nlp(text)
    feats = [
        function_word_freq(doc),
        avg_sentence_length(doc),
        passive_voice_ratio(doc),
        *pos_tag_distribution(doc),
        textstat.flesch_reading_ease(text),
        textstat.gunning_fog(text)
    ]
    return np.array(feats, dtype=np.float32)

def get_cls_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()

# Load input JSONL
input_file = sys.argv[1] if len(sys.argv) > 1 else "input.jsonl"
output_file = sys.argv[2] if len(sys.argv) > 2 else "predictions.jsonl"

with open(input_file, 'r') as f:
    data = [json.loads(line) for line in f]

ids = [item["id"] for item in data]
texts = [item["text"] for item in data]

# Extract features
X_stylo = np.vstack([extract_features(text) for text in texts])
X_cls = np.vstack([get_cls_embedding(text) for text in texts])
X_combined = np.hstack((X_stylo, X_cls))

# Predict
lr_probs = lr.predict_proba(X_combined)[:, 1]
xgb_probs = xgb.predict_proba(X_combined)[:, 1]
ensemble_probs = (lr_probs + xgb_probs) / 2

# Save output
with open(output_file, 'w') as f:
    for id_, score in zip(ids, ensemble_probs):
        f.write(json.dumps({"id": id_, "score": float(score)}) + "\n")
