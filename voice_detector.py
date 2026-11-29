"""Lightweight, dataset-trained audio anti-spoof baseline (MFCC + classifier)."""
from pathlib import Path
import pickle

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "voice_antispoof_baseline.pkl"


def extract_audio_features(path):
    import numpy as np
    import librosa
    y, sr = librosa.load(path, sr=16000, mono=True, duration=8.0)
    if y.size == 0:
        raise ValueError(f"No audio samples: {path}")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    delta = librosa.feature.delta(mfcc)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_flatness = librosa.feature.spectral_flatness(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    features = np.concatenate([
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(delta, axis=1), np.std(delta, axis=1),
        [float(np.mean(spectral_centroid)), float(np.std(spectral_centroid)),
         float(np.mean(spectral_flatness)), float(np.mean(zcr))]
    ]).astype(np.float32)
    return features


def train_from_manifest(manifest_path=None):
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.preprocessing import LabelEncoder
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    manifest_path = Path(manifest_path or ROOT / "data/voice/manifest.csv")
    if not manifest_path.exists():
        raise FileNotFoundError("Voice dataset manifest missing. Run scripts/prepare_voice_dataset.py first.")
    df = pd.read_csv(manifest_path)
    train_df = df[df.split == "train"].copy()
    dev_df = df[df.split == "dev"].copy()
    if train_df.empty:
        raise ValueError("Manifest has no training split.")
    if dev_df.empty:
        raise ValueError("Manifest has no development split; separate train/dev is required.")
    X_train = [extract_audio_features(ROOT / p) for p in train_df.path]
    X_dev = [extract_audio_features(ROOT / p) for p in dev_df.path]
    y_train, y_dev = train_df.label.astype(str).values, dev_df.label.astype(str).values
    clf = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1))
    clf.fit(X_train, y_train)
    pred = clf.predict(X_dev)
    accuracy = float(accuracy_score(y_dev, pred))
    report = classification_report(y_dev, pred, output_dict=True, zero_division=0)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(clf, f)
    return {"accuracy": accuracy, "report": report, "model_path": str(MODEL_PATH),
            "train_count": len(train_df), "dev_count": len(dev_df)}


def load_detector():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Voice anti-spoof model is not trained yet. Prepare dataset and run training.")
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def predict_file(audio_path, model=None):
    import numpy as np
    model = model or load_detector()
    features = extract_audio_features(audio_path).reshape(1, -1)
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    scores = {str(c): float(p) for c, p in zip(classes, probabilities)}
    label = str(model.predict(features)[0])
    fake_score = scores.get("fake", 0.0)
    return {"label": label, "fake_probability": fake_score, "probabilities": scores,
            "note": "Dataset-trained baseline. Results are experimental and should not be used as proof of authenticity."}
