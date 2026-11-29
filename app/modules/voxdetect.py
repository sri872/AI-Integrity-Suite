"""VoxDetect signal analysis scaffold based on the supplied presentation.

The presentation describes a Wav2Vec2 deepfake model and voiceprint enrollment,
but their trained weights/data are not included. This module reports those
signals as unavailable rather than inventing results.
"""
from dataclasses import dataclass, field
from pathlib import Path

WEIGHTS = {"deepfake": 0.50, "prosody": 0.25, "voiceprint": 0.15, "context": 0.10}
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
MAX_AUDIO_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_DURATION_SECONDS = 300.0  # 5 minutes


@dataclass
class AudioMetrics:
    duration_seconds: float
    sample_rate: int
    rms: float
    silence_ratio: float
    pitch_variation: float | None
    speaking_rate_proxy: float | None
    channels: int = 1
    peak_amplitude: float = 0.0
    zero_crossing_rate: float = 0.0
    spectral_centroid_hz: float = 0.0
    is_silent: bool = False
    quality_warnings: list[str] = field(default_factory=list)


def validate_audio_bytes(audio_bytes, filename=None, max_bytes=MAX_AUDIO_BYTES):
    """Validate raw uploaded audio bytes and optional filename extension."""
    if not audio_bytes or not isinstance(audio_bytes, (bytes, bytearray)):
        raise ValueError("Uploaded audio file is empty.")
    if len(audio_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(f"Audio file exceeds the {limit_mb:.0f} MB size limit.")
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(f"Unsupported audio format '{ext}'. Supported formats: {supported}")


def _load_mono_audio(audio_bytes, filename=None):
    """Decode audio bytes into mono float32 waveform, sample rate, and original channel count."""
    import io
    import numpy as np
    import librosa

    validate_audio_bytes(audio_bytes, filename=filename)

    try:
        y_raw, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=False)
    except Exception as exc:
        raise ValueError(
            "Could not decode audio file. The file may be corrupted or use an unsupported codec."
        ) from exc

    if y_raw is None or y_raw.size == 0 or sr is None or sr <= 0:
        raise ValueError("Audio file contains no readable samples.")

    if y_raw.ndim == 1:
        channels = 1
        y = y_raw
    else:
        channels = int(y_raw.shape[0])
        y = librosa.to_mono(y_raw)

    y = np.asarray(y, dtype=np.float32)
    if not np.all(np.isfinite(y)):
        raise ValueError("Audio file contains invalid non-finite samples.")

    return y, int(sr), channels


def extract_metrics(audio_bytes, filename=None):
    """Extract measured audio/prosody features. Requires librosa + soundfile."""
    import numpy as np
    import librosa

    y, sr, channels = _load_mono_audio(audio_bytes, filename=filename)
    duration = float(librosa.get_duration(y=y, sr=sr))
    if duration <= 0.0:
        raise ValueError("Audio clip has zero duration.")
    if duration > MAX_DURATION_SECONDS:
        raise ValueError(
            f"Audio clip is {duration:.1f}s long, which exceeds the {MAX_DURATION_SECONDS:.0f}s limit."
        )

    rms = float(np.sqrt(np.mean(np.square(y))))
    peak = float(np.max(np.abs(y)))
    is_silent = rms < 1e-4

    frame_rms = librosa.feature.rms(y=y)[0]
    silence_ratio = float(np.mean(frame_rms < max(0.01, float(frame_rms.mean()) * 0.15)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
    spectral_centroid_hz = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))

    pitch_variation = None
    if not is_silent and duration >= 0.1:
        try:
            f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
            voiced = f0[(f0 >= 65) & (f0 <= 400)]
            if voiced.size > 1:
                pitch_variation = float(np.std(voiced) / (np.mean(voiced) + 1e-8))
        except Exception:
            pitch_variation = None

    onset_count = 0 if is_silent else int(len(librosa.onset.onset_detect(y=y, sr=sr, units="frames")))
    speaking_rate_proxy = float(onset_count / max(duration, 1e-8))

    warnings = []
    if is_silent:
        warnings.append("Audio appears silent or near-silent (very low RMS energy).")
    if peak >= 0.99:
        warnings.append("Audio clipping detected (peak amplitude >= 0.99).")
    if duration < 0.5:
        warnings.append("Clip is shorter than 0.5s; pitch and speaking-rate estimates may be unreliable.")
    if sr < 16000:
        warnings.append(f"Low sample rate ({sr} Hz); 16,000 Hz or higher is recommended.")

    return AudioMetrics(
        duration_seconds=duration,
        sample_rate=sr,
        rms=rms,
        silence_ratio=silence_ratio,
        pitch_variation=pitch_variation,
        speaking_rate_proxy=speaking_rate_proxy,
        channels=channels,
        peak_amplitude=peak,
        zero_crossing_rate=zcr,
        spectral_centroid_hz=spectral_centroid_hz,
        is_silent=is_silent,
        quality_warnings=warnings,
    )


def create_audio_visualizations(audio_bytes, filename=None):
    """Create waveform and log-mel spectrogram figures for Streamlit display."""
    import numpy as np
    import librosa
    import librosa.display
    import matplotlib.pyplot as plt

    y, sr, _ = _load_mono_audio(audio_bytes, filename=filename)
    fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(9, 5.2), dpi=120)

    times = np.linspace(0, len(y) / sr, num=len(y))
    ax_wave.plot(times, y, color="#2563eb", linewidth=0.7)
    ax_wave.set_title("Waveform (Amplitude vs Time)")
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_ylim(-1.05, 1.05)
    ax_wave.grid(alpha=0.25)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax_spec, cmap="magma")
    ax_spec.set_title("Log-Mel Spectrogram")
    fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")

    fig.tight_layout()
    return fig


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
