"""Lightweight NLP context classifier trained on the bundled synthetic dataset.

This is a demonstration model, not a validated fraud detector.
"""
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "voice_context_dataset.csv"

def load_dataset():
    data = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Context dataset must contain text and label columns.")
    return data

def train_classifier():
    data = load_dataset()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    model.fit(data["text"].astype(str), data["label"].astype(str))
    return model

def analyze_text(text, model=None):
    text = str(text).strip()
    if not text:
        raise ValueError("Enter or provide a transcript to analyze.")
    model = model or train_classifier()
    probabilities = model.predict_proba([text])[0]
    labels = model.classes_
    scores = {str(label): float(score) for label, score in zip(labels, probabilities)}
    prediction = str(model.predict([text])[0])
    return {"label": prediction, "confidence": scores[prediction], "probabilities": scores,
            "note": "Experimental NLP classifier trained on a bundled synthetic dataset. Do not rely on it alone for financial or security decisions."}
