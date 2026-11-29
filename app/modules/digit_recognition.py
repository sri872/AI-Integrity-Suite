"""MNIST handwritten digit recognition, adapted from the uploaded notebook."""
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "digit_model.keras"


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


def train_model(epochs=2, batch_size=32):
    import tensorflow as tf
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., None]
    x_test = x_test[..., None]
    model = build_model()
    history = model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size,
                        validation_data=(x_test, y_test), verbose=1)
    score = model.evaluate(x_test, y_test, verbose=0)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    return model, history, {"loss": float(score[0]), "accuracy": float(score[1])}


def load_model():
    import tensorflow as tf
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Digit model is not trained yet. Train it from the app first.")
    return tf.keras.models.load_model(MODEL_PATH)


def predict_digit(model, image):
    """Accept a PIL image; normalize/resize and return digit plus confidence."""
    import numpy as np
    from PIL import Image, ImageOps
    image = ImageOps.grayscale(image).resize((28, 28))
    array = np.asarray(image, dtype=np.float32) / 255.0
    # MNIST is white digit on black. Invert common black-on-white uploads.
    if array.mean() > 0.5:
        array = 1.0 - array
    prediction = model.predict(array.reshape(1, 28, 28, 1), verbose=0)[0]
    return int(np.argmax(prediction)), float(np.max(prediction)), prediction
