import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.modules import digit_recognition as dr


def _make_digit_image(mode="RGB", size=(100, 100), bg=255, fg=0):
    if mode == "RGBA":
        img = Image.new("RGBA", size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(img)
        draw.line([(30, 20), (70, 20), (45, 85)], fill=(0, 0, 0, 255), width=8)
        return img
    img = Image.new(mode, size, bg)
    draw = ImageDraw.Draw(img)
    draw.line([(30, 20), (70, 20), (45, 85)], fill=fg, width=8)
    return img


def test_preprocess_handles_rgb_white_background():
    img = _make_digit_image(mode="RGB", size=(120, 80), bg=(255, 255, 255), fg=(0, 0, 0))
    arr = dr.preprocess_digit_image(img)
    assert arr.shape == (28, 28)
    assert arr.dtype == np.float32
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0
    # Background corners should be dark (0), stroke should be bright (> 0.5)
    assert arr[0, 0] < 0.1
    assert arr.max() > 0.8


def test_preprocess_handles_rgba_transparency():
    img = _make_digit_image(mode="RGBA", size=(80, 80))
    arr = dr.preprocess_digit_image(img)
    assert arr.shape == (28, 28)
    assert arr[0, 0] < 0.1
    assert arr.max() > 0.8


def test_preprocess_handles_dark_background_without_inverting():
    img = _make_digit_image(mode="L", size=(64, 64), bg=0, fg=255)
    arr = dr.preprocess_digit_image(img)
    assert arr.shape == (28, 28)
    assert arr[0, 0] < 0.1
    assert arr.max() > 0.8


def test_preprocess_rejects_invalid_input():
    with pytest.raises(ValueError):
        dr.preprocess_digit_image(None)
    with pytest.raises(ValueError):
        dr.preprocess_digit_image(Image.new("L", (0, 10)))


def test_predict_digit_and_top_predictions_with_mock_model():
    class MockModel:
        def predict(self, x, verbose=0):
            assert x.shape == (1, 28, 28, 1)
            probs = np.zeros((1, 10), dtype=np.float32)
            probs[0, 7] = 0.75
            probs[0, 1] = 0.20
            probs[0, 2] = 0.05
            return probs

    img = _make_digit_image(mode="L", size=(40, 40), bg=255, fg=0)
    digit, confidence, probs = dr.predict_digit(MockModel(), img)
    assert digit == 7
    assert confidence == pytest.approx(0.75)
    top3 = dr.get_top_predictions(probs, top_k=3)
    assert [d for d, _ in top3] == [7, 1, 2]


def test_load_model_missing_raises_file_not_found(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "MODEL_PATH", tmp_path / "missing.keras")
    monkeypatch.setattr(dr, "META_PATH", tmp_path / "missing_meta.json")
    status = dr.get_model_status()
    assert status["trained"] is False
    assert status["metadata"] is None
    with pytest.raises(FileNotFoundError):
        dr.load_model()
