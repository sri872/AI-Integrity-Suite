"""Lightweight NLP context classifier trained on the bundled synthetic dataset.

This is a demonstration model, not a validated fraud detector.
"""
from functools import lru_cache
from pathlib import Path
import re
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "voice_context_dataset.csv"
MAX_TEXT_LENGTH = 5000

SUSPICIOUS_PATTERNS = {
    "Urgency / Pressure": [
        r"\bimmediately\b", r"\burgent(?:ly)?\b", r"\bright now\b", r"\bact now\b",
        r"\bexpires\b", r"\btoday\b", r"\bwithin \w+ minutes\b",
    ],
    "Secrecy / Isolation": [
        r"\bdo not tell\b", r"\bdon't tell\b", r"\bkeep (?:this |it )?(?:a )?secret\b",
        r"\bconfidential\b", r"\bdo not hang up\b", r"\bdo not call\b", r"\bwithout calling\b",
        r"\bignore verification\b",
    ],
    "Financial / Payment Request": [
        r"\bmoney\b", r"\bfunds\b", r"\btransfer\b", r"\bwire\b", r"\bgift cards?\b",
        r"\bcrypto(?:currency)?\b", r"\bwallet\b", r"\bpay\b", r"\bpayment\b", r"\bcash\b",
    ],
    "Credential / Access Request": [
        r"\botp\b", r"\bone time password\b", r"\bpassword\b", r"\bpin\b",
        r"\bverification code\b", r"\blogin code\b", r"\bcard (?:details|number)\b",
        r"\bremote access\b", r"\bsecurity answers\b", r"\bprivate information\b",
    ],
    "Threat / Coercion": [
        r"\bfrozen\b", r"\bblocked\b", r"\barrest(?:ed)?\b", r"\blegal case\b",
        r"\binfected\b", r"\bcompromised\b", r"\bfine\b", r"\bdanger\b",
    ],
}


def load_dataset():
    data = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Context dataset must contain text and label columns.")
    cleaned = data.dropna(subset=["text", "label"]).copy()
    cleaned["text"] = cleaned["text"].astype(str).str.strip()
    cleaned["label"] = cleaned["label"].astype(str).str.strip().str.lower()
    cleaned = cleaned[cleaned["text"] != ""]
    return cleaned


def get_dataset_summary():
    """Return summary metadata about the bundled synthetic dataset."""
    data = load_dataset()
    counts = data["label"].value_counts().to_dict()
    return {
        "total_samples": int(len(data)),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "dataset_path": str(DATA_PATH),
        "is_synthetic": True,
    }


def train_classifier():
    data = load_dataset()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    model.fit(data["text"].astype(str), data["label"].astype(str))
    return model


@lru_cache(maxsize=1)
def get_cached_classifier():
    return train_classifier()


def detect_risk_indicators(text):
    """Identify transparent rule-based linguistic risk patterns in text."""
    indicators = []
    for category, patterns in SUSPICIOUS_PATTERNS.items():
        matches = []
        for pattern in patterns:
            for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                matched_text = m.group(0)
                if matched_text.lower() not in {x.lower() for x in matches}:
                    matches.append(matched_text)
        if matches:
            indicators.append({"category": category, "matches": matches})
    return indicators


def _extract_top_contributing_terms(model, text, top_k=5):
    """Extract TF-IDF terms present in the text that most push toward suspicious vs legitimate."""
    try:
        vectorizer = model.named_steps["tfidf"]
        clf = model.named_steps["classifier"]
        vec = vectorizer.transform([text])
        if vec.nnz == 0:
            return []
        feature_names = vectorizer.get_feature_names_out()
        coefs = clf.coef_[0]
        # Positive coef corresponds to classes_[1]; flip sign if classes_[1] is not "suspicious".
        sign = 1.0 if str(clf.classes_[1]).lower() == "suspicious" else -1.0
        contributions = []
        for idx, tfidf_val in zip(vec.indices, vec.data):
            weight = float(tfidf_val * coefs[idx] * sign)
            contributions.append((str(feature_names[idx]), weight))
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return contributions[:top_k]
    except Exception:
        return []


def analyze_text(text, model=None):
    if text is None:
        raise ValueError("Enter or provide a transcript to analyze.")
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        raise ValueError("Enter or provide a transcript to analyze.")

    warnings = []
    if len(cleaned) > MAX_TEXT_LENGTH:
        cleaned = cleaned[:MAX_TEXT_LENGTH]
        warnings.append(f"Input truncated to {MAX_TEXT_LENGTH} characters.")

    alnum_tokens = re.findall(r"[A-Za-z0-9]+", cleaned)
    if not alnum_tokens:
        warnings.append("Input contains no alphanumeric words; prediction reflects baseline model prior only.")

    model = model or get_cached_classifier()
    probabilities = model.predict_proba([cleaned])[0]
    labels = model.classes_
    scores = {str(label): float(score) for label, score in zip(labels, probabilities)}
    prediction = str(model.predict([cleaned])[0])

    return {
        "label": prediction,
        "confidence": scores[prediction],
        "probabilities": scores,
        "risk_indicators": detect_risk_indicators(cleaned),
        "top_contributing_terms": _extract_top_contributing_terms(model, cleaned),
        "warnings": warnings,
        "is_demo_model": True,
        "note": (
            "Demonstration NLP classifier trained on a 60-sample synthetic dataset. "
            "Do not rely on it for real-world fraud or security decisions."
        ),
    }
