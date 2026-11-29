"""Lightweight, dataset-trained audio anti-spoof baseline (MFCC + classifier)."""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import pickle

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "voice_antispoof_baseline.pkl"
META_PATH = ROOT / "models" / "voice_antispoof_meta.json"
MANIFEST_PATH = ROOT / "data" / "voice" / "manifest.csv"

logger = logging.getLogger(__name__)


def get_model_status():
    """Return availability and recorded metadata for the voice anti-spoof baseline."""
    trained = MODEL_PATH.exists()
    manifest_available = MANIFEST_PATH.exists()
    metadata = None
    if trained and META_PATH.exists():
        try:
            metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            metadata = None
    return {
        "trained": trained,
        "manifest_available": manifest_available,
        "model_path": str(MODEL_PATH),
        "manifest_path": str(MANIFEST_PATH),
        "metadata": metadata,
    }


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


def _extract_one(args):
    audio_path_str, label = args
    try:
        return extract_audio_features(audio_path_str), label, None
    except Exception as exc:
        return None, None, f"{audio_path_str}: {exc}"


def _extract_split_features(df):
    items = []
    for row in df.itertuples(index=False):
        audio_path = Path(row.path)
        if not audio_path.is_absolute():
            audio_path = ROOT / audio_path
        items.append((str(audio_path), str(row.label)))

    features, labels = [], []
    skipped = 0

    if len(items) >= 200:
        from concurrent.futures import ProcessPoolExecutor
        import os

        workers = min(8, os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for feat, lbl, err in pool.map(_extract_one, items, chunksize=64):
                if err is not None:
                    skipped += 1
                    logger.warning("Skipping unreadable audio %s", err)
                else:
                    features.append(feat)
                    labels.append(lbl)
    else:
        for audio_path_str, label in items:
            try:
                features.append(extract_audio_features(audio_path_str))
                labels.append(label)
            except Exception as exc:
                skipped += 1
                logger.warning("Skipping unreadable audio %s: %s", audio_path_str, exc)

    return features, labels, skipped


def train_from_manifest(manifest_path=None):
    import time
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer

    t0 = time.time()

    manifest_path = Path(manifest_path or MANIFEST_PATH)
    if not manifest_path.exists():
        raise FileNotFoundError("Voice dataset manifest missing. Run scripts/prepare_voice_dataset.py first.")

    df = pd.read_csv(manifest_path)
    required_cols = {"split", "path", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Manifest must contain columns: {sorted(required_cols)}")

    train_df = df[df.split == "train"].copy()
    dev_df = df[df.split == "dev"].copy()
    if train_df.empty:
        raise ValueError("Manifest has no training split.")
    if dev_df.empty:
        raise ValueError("Manifest has no development split; separate train/dev is required.")

    # Guard against accidental leakage between train and dev.
    if "utterance" in df.columns:
        utt_overlap = set(train_df.utterance) & set(dev_df.utterance)
        if utt_overlap:
            raise ValueError(
                f"Dataset leakage detected: {len(utt_overlap)} utterance(s) appear in both train and dev."
            )
    if "speaker" in df.columns:
        train_spk = {s for s in train_df.speaker.dropna().astype(str) if s}
        dev_spk = {s for s in dev_df.speaker.dropna().astype(str) if s}
        spk_overlap = train_spk & dev_spk
        if spk_overlap:
            logger.warning(
                "Speaker overlap between train and dev (%d speaker(s)). Metrics may be optimistic.",
                len(spk_overlap),
            )

    X_train, y_train, skipped_train = _extract_split_features(train_df)
    X_dev, y_dev, skipped_dev = _extract_split_features(dev_df)
    if not X_train or not X_dev:
        raise ValueError("No valid audio features could be extracted from train or dev split.")
    if len(set(y_train)) < 2:
        raise ValueError("Training split must contain both 'real' and 'fake' samples.")

    clf = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_dev)
    accuracy = float(accuracy_score(y_dev, pred))
    report = classification_report(y_dev, pred, output_dict=True, zero_division=0)
    labels_order = sorted(set(y_train) | set(y_dev))
    cm = confusion_matrix(y_dev, pred, labels=labels_order).tolist()
    duration_seconds = float(time.time() - t0)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(clf, f)

    meta = {
        "dev_accuracy": accuracy,
        "labels": labels_order,
        "confusion_matrix": cm,
        "classification_report": report,
        "train_count": len(y_train),
        "dev_count": len(y_dev),
        "skipped_train": skipped_train,
        "skipped_dev": skipped_dev,
        "duration_seconds": duration_seconds,
        "classes": sorted(set(y_train)),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "accuracy": accuracy,
        "report": report,
        "labels": labels_order,
        "confusion_matrix": cm,
        "model_path": str(MODEL_PATH),
        "train_count": len(y_train),
        "dev_count": len(y_dev),
        "skipped_train": skipped_train,
        "skipped_dev": skipped_dev,
        "duration_seconds": duration_seconds,
    }


def load_detector():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Voice anti-spoof model is not trained yet. Prepare dataset and run training.")
    try:
        with MODEL_PATH.open("rb") as f:
            return pickle.load(f)
    except Exception as exc:
        raise RuntimeError(
            "Saved voice anti-spoof model could not be loaded. Please re-run training."
        ) from exc


def predict_file(audio_path, model=None):
    model = model or load_detector()
    features = extract_audio_features(audio_path).reshape(1, -1)
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    scores = {str(c): float(p) for c, p in zip(classes, probabilities)}
    label = str(model.predict(features)[0])
    fake_score = scores.get("fake", 0.0)
    return {
        "label": label,
        "fake_probability": fake_score,
        "probabilities": scores,
        "note": "Dataset-trained baseline. Results are experimental and should not be used as proof of authenticity.",
    }
