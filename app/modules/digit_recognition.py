"""MNIST handwritten digit recognition, adapted from the uploaded notebook."""
from datetime import datetime, timezone
import json
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "digit_model.keras"
META_PATH = Path(__file__).resolve().parents[2] / "models" / "digit_model_meta.json"


def build_model():
    import tensorflow as tf

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def get_model_status():
    """Return current saved model availability and recorded training metadata."""
    exists = MODEL_PATH.exists()
    metadata = None
    if exists and META_PATH.exists():
        try:
            metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            metadata = None
    return {
        "trained": exists,
        "model_path": str(MODEL_PATH),
        "size_bytes": MODEL_PATH.stat().st_size if exists else None,
        "metadata": metadata,
    }


def train_model(epochs=2, batch_size=32, force_retrain=True, progress_callback=None):
    """Train the MNIST CNN or reuse the saved model if force_retrain is False."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers.")

    if not force_retrain and MODEL_PATH.exists():
        model = load_model()
        status = get_model_status()
        meta = status["metadata"] or {}
        metrics = {
            "loss": meta.get("loss"),
            "accuracy": meta.get("accuracy"),
            "reused_existing": True,
        }
        return model, None, metrics

    import tensorflow as tf

    try:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    except Exception as exc:
        raise RuntimeError(
            "Failed to load or download the MNIST dataset. Check your internet connection or Keras cache."
        ) from exc

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., None]
    x_test = x_test[..., None]

    callbacks = []
    if progress_callback is not None:
        class _ProgressCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress_callback(epoch + 1, epochs, logs or {})

        callbacks.append(_ProgressCallback())

    model = build_model()
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1,
    )
    score = model.evaluate(x_test, y_test, verbose=0)
    metrics = {"loss": float(score[0]), "accuracy": float(score[1]), "reused_existing": False}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    meta = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, history, metrics


def load_model():
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Digit model is not trained yet. Train it from the app first.")
    try:
        return tf.keras.models.load_model(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Saved digit model could not be loaded (it may be corrupted). Please re-train the model."
        ) from exc


def preprocess_digit_image(image):
    """Normalize an uploaded PIL image (RGB, RGBA, grayscale, any size) to 28x28 MNIST format."""
    import numpy as np
    from PIL import Image, ImageOps

    if image is None or not isinstance(image, Image.Image):
        raise ValueError("Invalid image input. Expected a PIL Image.")
    if image.width == 0 or image.height == 0:
        raise ValueError("Uploaded image has zero width or height.")

    # Composite transparent images onto a white background before grayscale conversion.
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba)
        gray = composited.convert("L")
    else:
        gray = ImageOps.grayscale(image)

    arr = np.asarray(gray, dtype=np.float32) / 255.0

    # Inspect border pixels to determine background polarity (MNIST is white digit on black).
    if arr.shape[0] >= 4 and arr.shape[1] >= 4:
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        bg_estimate = float(np.median(border))
    else:
        bg_estimate = float(arr.mean())

    if bg_estimate > 0.5:
        arr = 1.0 - arr

    # Suppress faint background noise (e.g. off-white paper photos) while preserving stroke smoothness.
    floor = float(np.percentile(arr, 15))
    if 0.0 < floor < 0.35:
        arr = np.clip(arr - floor, 0.0, 1.0)
    peak = float(arr.max())
    if peak > 0.0:
        arr = arr / peak

    # Crop to digit bounding box and center into a 20x20 box inside a 28x28 canvas (MNIST convention).
    fg_mask = arr > 0.15
    if np.any(fg_mask):
        ys, xs = np.where(fg_mask)
        cropped = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        h, w = cropped.shape
        scale = 20.0 / max(h, w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        pil_crop = Image.fromarray((cropped * 255.0).astype(np.uint8), mode="L")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        resized = np.asarray(pil_crop.resize((new_w, new_h), resampling), dtype=np.float32) / 255.0

        canvas = np.zeros((28, 28), dtype=np.float32)
        y_offset = (28 - new_h) // 2
        x_offset = (28 - new_w) // 2
        canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
        return canvas

    return np.zeros((28, 28), dtype=np.float32)


def get_top_predictions(probabilities, top_k=3):
    """Return top-k (digit, probability) pairs sorted by probability descending."""
    import numpy as np

    probs = np.asarray(probabilities, dtype=np.float32).ravel()
    indices = np.argsort(probs)[::-1][:top_k]
    return [(int(idx), float(probs[idx])) for idx in indices]


def predict_digit(model, image):
    """Accept a PIL image; normalize/resize and return digit, confidence, and probability array."""
    import numpy as np

    array = preprocess_digit_image(image)
    prediction = model.predict(array.reshape(1, 28, 28, 1), verbose=0)[0]
    return int(np.argmax(prediction)), float(np.max(prediction)), prediction
