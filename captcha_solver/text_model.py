"""Fixed-length CNN recognizer for text CAPTCHA datasets."""

import csv
import json
import os
from typing import Tuple

import cv2
import numpy as np


IMAGE_WIDTH = 320
IMAGE_HEIGHT = 112
DEFAULT_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def prepare_text_image(image: np.ndarray) -> np.ndarray:
    """Resize an OpenCV image to RGB uint8 input for the network."""
    if image is None:
        raise ValueError("Image is empty")
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError("Text image must have 1, 3, or 4 channels")
    resized = cv2.resize(rgb, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def build_model(num_characters: int, text_length: int):
    """Create a compact CNN with one classification head per character slot."""
    import tensorflow as tf

    if text_length <= 0:
        raise ValueError("text_length must be greater than zero")
    inputs = tf.keras.Input(
        shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=tf.uint8, name="captcha_rgb"
    )
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    # Preserve left-to-right character order while reducing the feature map to
    # one spatial bin per expected character position.
    x = tf.keras.layers.Resizing(1, text_length, interpolation="bilinear")(x)
    x = tf.keras.layers.Reshape((text_length, 128))(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_characters, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="captcha_text_cnn")

    def sequence_accuracy(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        predicted = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        return tf.reduce_mean(
            tf.cast(tf.reduce_all(tf.equal(y_true, predicted), axis=-1), tf.float32)
        )

    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="character_accuracy"),
            sequence_accuracy,
        ],
    )
    return model


class TextRecognizer:
    def __init__(self, model, alphabet: str, text_length: int):
        self.model = model
        self.alphabet = alphabet
        self.text_length = text_length

    @classmethod
    def load(cls, model_path: str, vocabulary_path: str) -> "TextRecognizer":
        import tensorflow as tf

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                "No trained text model exists at {}. Collect and label samples, "
                "then run `python -m captcha_solver.train_text`.".format(model_path)
            )
        if not os.path.isfile(vocabulary_path):
            raise FileNotFoundError(
                "Character vocabulary not found at {}".format(vocabulary_path)
            )
        with open(vocabulary_path, "r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        alphabet = metadata.get("alphabet", "")
        if not alphabet:
            raise ValueError("Vocabulary file has no alphabet")
        model = tf.keras.models.load_model(model_path, compile=False)
        text_length = int(metadata.get("text_length", model.output_shape[1]))
        return cls(model, alphabet, text_length)

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        tensor = np.expand_dims(prepare_text_image(image), axis=0)
        probabilities = self.model.predict(tensor, verbose=0)[0]
        indices = np.argmax(probabilities, axis=-1)
        text = "".join(self.alphabet[int(index)] for index in indices)
        confidence = float(np.mean(np.max(probabilities, axis=-1)))
        return text, confidence


def read_labeled_samples(
    csv_path: str, alphabet: str = DEFAULT_ALPHABET
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Read non-empty labels from a collector-created filename,text CSV."""
    sample_rows = []
    label_lengths = set()
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "filename" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError("CSV must contain filename and text columns")
        for line_number, row in enumerate(reader, start=2):
            label = (row.get("text") or "").strip().upper()
            if not label:
                continue
            label_lengths.add(len(label))
            unknown = sorted(set(label) - set(alphabet))
            if unknown:
                raise ValueError(
                    "{} line {} contains characters outside the alphabet: {}".format(
                        csv_path, line_number, "".join(unknown)
                    )
                )
            filename = (row.get("filename") or "").strip()
            image_path = filename if os.path.isabs(filename) else os.path.join(csv_dir, filename)
            encoded_label = [alphabet.index(character) for character in label]
            sample_rows.append((image_path, encoded_label, line_number))
    if not sample_rows:
        raise ValueError(
            "No labeled samples found. Fill the text column in {} first.".format(csv_path)
        )
    if len(label_lengths) != 1:
        raise ValueError(
            "{} contains labels with different lengths: {}. "
            "Train one fixed-length model per dataset.".format(
                csv_path, ", ".join(str(value) for value in sorted(label_lengths))
            )
        )
    image_values = []
    label_values = []
    for image_path, encoded_label, line_number in sample_rows:
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(
                "Could not read image from {} line {}: {}".format(
                    csv_path, line_number, image_path
                )
            )
        image_values.append(prepare_text_image(image))
        label_values.append(encoded_label)
    return (
        np.stack(image_values).astype(np.uint8),
        np.asarray(label_values, dtype=np.int32),
        next(iter(label_lengths)),
    )
