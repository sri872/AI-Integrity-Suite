import io
import numpy as np
import pytest
import soundfile as sf

from app.modules.voxdetect import (
    combine_available_signals,
    context_risk,
    extract_metrics,
    validate_audio_bytes,
)


def _make_wav_bytes(samples, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    return buf.getvalue()


def test_context_score_is_bounded():
    assert context_risk(True, True, True, True) == 100
    assert context_risk() == 0


def test_missing_model_signals_do_not_fake_overall_score():
    result = combine_available_signals(deepfake_score=None, prosody_score=20,
                                      voiceprint_score=None, context_score=50)
    assert result["score"] is None
    assert result["classification"] == "INCOMPLETE ANALYSIS"
    assert set(result["missing_signals"]) == {"deepfake", "voiceprint"}


def test_weighted_score_when_all_signals_present():
    result = combine_available_signals(20, 40, 60, 80)
    assert result["score"] == 37.0
    assert result["classification"] == "MEDIUM"


def test_validate_audio_rejects_empty_oversized_and_unsupported():
    with pytest.raises(ValueError, match="empty"):
        validate_audio_bytes(b"")
    with pytest.raises(ValueError, match="limit"):
        validate_audio_bytes(b"x" * 100, max_bytes=50)
    with pytest.raises(ValueError, match="Unsupported audio format"):
        validate_audio_bytes(b"abc", filename="clip.txt")


def test_extract_metrics_rejects_corrupt_bytes():
    with pytest.raises(ValueError, match="Could not decode"):
        extract_metrics(b"not-a-valid-audio-stream", filename="bad.wav")


def test_extract_metrics_on_valid_wav_bytes():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.3 * np.sin(2 * np.pi * (150.0 + 30.0 * np.sin(2 * np.pi * 3.0 * t)) * t)
    wav_bytes = _make_wav_bytes(tone, sr=sr)

    metrics = extract_metrics(wav_bytes, filename="tone.wav")
    assert metrics.sample_rate == sr
    assert metrics.channels == 1
    assert metrics.duration_seconds == pytest.approx(1.0, abs=0.05)
    assert metrics.rms > 0.1
    assert metrics.is_silent is False
    assert metrics.pitch_variation is not None


def test_extract_metrics_flags_silent_audio():
    sr = 16000
    silent = np.zeros(sr, dtype=np.float32)
    wav_bytes = _make_wav_bytes(silent, sr=sr)

    metrics = extract_metrics(wav_bytes, filename="silent.wav")
    assert metrics.is_silent is True
    assert metrics.pitch_variation is None
    assert any("silent" in w.lower() for w in metrics.quality_warnings)
