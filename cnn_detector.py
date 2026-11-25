"""Threat / no-threat CNN classifier for person crops (trained by threat_cnn.py)."""
import cv2
import numpy as np

IMG_SIZE = 150  # input size the CNN is trained on


def build_model():
    """The CNN architecture, shared by training (threat_cnn.py) and inference."""
    import keras
    from keras import layers

    return keras.Sequential([
        keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])


def load_threat_model(path="threat_cnn.h5"):
    """Load the trained classifier. TensorFlow is imported here because it is slow to load."""
    from keras.models import load_model

    try:
        return load_model(path, compile=False)
    except (TypeError, ValueError):
        # Files saved by old Keras 2.x store a model config that Keras 3 cannot parse,
        # but their weights still fit this architecture.
        model = build_model()
        model.load_weights(path)
        return model


def threat_probabilities(model, images_bgr):
    """Return P(threat) for each BGR image (e.g. person crops from OpenCV).

    Preprocessing matches training: RGB, 150x150, pixel values scaled to 0-1.
    Training folders are sorted alphabetically, so nthreat = 0 and threat = 1.
    """
    if not images_bgr:
        return []
    batch = np.stack([
        cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE))
        for img in images_bgr
    ]).astype("float32") / 255.0
    return np.asarray(model(batch, training=False)).reshape(-1).tolist()
