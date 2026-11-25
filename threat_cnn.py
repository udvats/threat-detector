"""Train the threat / no-threat CNN used by threat_detection_cnn.py.

Expected data layout (not included in the repo):
    data/train/nthreat/       images of people without a weapon
    data/train/threat/        images of people holding a weapon
    data/validation/nthreat/
    data/validation/threat/

Usage:
    python threat_cnn.py --epochs 100
"""
import argparse

import keras
import tensorflow as tf
from keras import layers

from cnn_detector import IMG_SIZE, build_model

CLASS_NAMES = ["nthreat", "threat"]  # label 0 = no threat, 1 = threat


def load_split(directory, batch_size, shuffle):
    return keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def main():
    parser = argparse.ArgumentParser(description="Train the threat / no-threat CNN")
    parser.add_argument("--train-dir", default="data/train")
    parser.add_argument("--val-dir", default="data/validation")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", default="threat_cnn.h5")
    args = parser.parse_args()

    augment = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomZoom(0.2)])
    # Scale pixels to 0-1 outside the model, so inference (cnn_detector.py) must do the same.
    train = (load_split(args.train_dir, args.batch_size, shuffle=True)
             .map(lambda x, y: (augment(x, training=True) / 255.0, y))
             .prefetch(tf.data.AUTOTUNE))
    val = (load_split(args.val_dir, args.batch_size, shuffle=False)
           .map(lambda x, y: (x / 255.0, y))
           .prefetch(tf.data.AUTOTUNE))

    model = build_model()
    model.compile(loss="binary_crossentropy", optimizer="rmsprop", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=args.epochs)
    model.save(args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
