"""VoxDetect signal analysis scaffold based on the supplied presentation.

The presentation describes a Wav2Vec2 deepfake model and voiceprint enrollment,
but their trained weights/data are not included. This module reports those
signals as unavailable rather than inventing results.
"""
from dataclasses import dataclass

WEIGHTS = {"deepfake": 0.50, "prosody": 0.25, "voiceprint": 0.15, "context": 0.10}

@dataclass
class AudioMetrics:
    duration_seconds: float
    sample_rate: int
    rms: float
    silence_ratio: float
    pitch_variation: float | None
    speaking_rate_proxy: float | None


def extract_metrics(audio_bytes):
    """Extract basic audio/prosody features. Requires librosa + soundfile."""
    import io
    import numpy as np
    import librosa
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
    if y.size == 0:
        raise ValueError("Audio file contains no readable samples.")
    rms = float(np.sqrt(np.mean(np.square(y))))
    frame_rms = librosa.feature.rms(y=y)[0]
    silence_ratio = float(np.mean(frame_rms < max(0.01, frame_rms.mean() * 0.15)))
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
    voiced = f0[(f0 >= 65) & (f0 <= 400)]
    pitch_variation = float(np.std(voiced) / (np.mean(voiced) + 1e-8)) if voiced.size else None
    onset_count = int(len(librosa.onset.onset_detect(y=y, sr=sr, units="frames")))
    speaking_rate_proxy = float(onset_count / max(librosa.get_duration(y=y, sr=sr), 1e-8))
    return AudioMetrics(float(librosa.get_duration(y=y, sr=sr)), int(sr), rms,
                       silence_ratio, pitch_variation, speaking_rate_proxy)


def prosody_risk(metrics):
    """A transparent heuristic indicator, not a trained detector."""
    if metrics.pitch_variation is None:
        return None
    score = 0.0
    # These simple thresholds are exploratory indicators, not validated thresholds.
    if metrics.pitch_variation < 0.08:
        score += 35
    elif metrics.pitch_variation < 0.14:
        score += 15
    if metrics.silence_ratio < 0.03 or metrics.silence_ratio > 0.45:
        score += 15
    if metrics.speaking_rate_proxy is not None and metrics.speaking_rate_proxy < 1.0:
        score += 10
    return min(100.0, score)


def context_risk(unknown_caller=False, urgent_request=False, financial_request=False,
                 sensitive_info_request=False):
    score = 0
    score += 20 if unknown_caller else 0
    score += 25 if urgent_request else 0
    score += 30 if financial_request else 0
    score += 25 if sensitive_info_request else 0
    return min(100, score)


def combine_available_signals(deepfake_score=None, prosody_score=None,
                              voiceprint_score=None, context_score=None):
    """Weighted score only when all four signals are supplied; no fake substitutions."""
    signals = {"deepfake": deepfake_score, "prosody": prosody_score,
               "voiceprint": voiceprint_score, "context": context_score}
    missing = [name for name, value in signals.items() if value is None]
    if missing:
        return {"score": None, "classification": "INCOMPLETE ANALYSIS",
                "missing_signals": missing, "signals": signals,
                "note": "Required trained model/profile signals are not available. No overall score is reported."}
    score = sum(WEIGHTS[name] * float(value) for name, value in signals.items())
    classification = "LOW" if score < 35 else "MEDIUM" if score < 65 else "HIGH"
    return {"score": round(score, 2), "classification": classification,
            "missing_signals": [], "signals": signals}
