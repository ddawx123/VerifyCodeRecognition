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


def build_model(num_characters: int, text_length: int, learning_rate: float = 1e-3):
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
        # Return one value per sample so Keras can aggregate uneven batches
        # correctly. Returning a batch mean here overweights the final batch.
        return tf.cast(tf.reduce_all(tf.equal(y_true, predicted), axis=-1), tf.float32)

    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="character_accuracy"),
            sequence_accuracy,
        ],
    )
    return model


class TextRecognizer:
    def __init__(self, model, alphabet: str, text_length: int, architecture: str = "fixed"):
        self.model = model
        self.alphabet = alphabet
        self.text_length = text_length
        self.architecture = architecture

    @classmethod
    def load(cls, model_path: str, vocabulary_path: str) -> "TextRecognizer":
        """Load one model or average predictions from compatible model paths."""
        import tensorflow as tf

        model_paths = (
            [os.fspath(model_path)]
            if isinstance(model_path, (str, os.PathLike))
            else [os.fspath(path) for path in model_path]
        )
        if not model_paths:
            raise ValueError("At least one text model path is required")
        missing_paths = [path for path in model_paths if not os.path.isfile(path)]
        if missing_paths:
            raise FileNotFoundError(
                "No trained text model exists at {}. Collect and label samples, "
                "then run `python -m captcha_solver.train_text`.".format(missing_paths[0])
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
        models = [
            tf.keras.models.load_model(path, compile=False) for path in model_paths
        ]
        model = models[0]
        declared_architecture = metadata.get("architecture", "fixed")
        if declared_architecture not in ("fixed", "ensemble"):
            raise ValueError(
                "Unknown text model architecture: {}".format(declared_architecture)
            )
        is_saved_ensemble = getattr(model, "name", "") == "captcha_text_ensemble"
        architecture = "ensemble" if len(models) > 1 or is_saved_ensemble else "fixed"
        if len(models) > 1:
            expected_input_shape = model.input_shape
            expected_output_shape = model.output_shape
            for index, member in enumerate(models[1:], start=2):
                if member.input_shape != expected_input_shape:
                    raise ValueError(
                        "Ensemble model {} has input shape {}; expected {}".format(
                            model_paths[index - 1], member.input_shape, expected_input_shape
                        )
                    )
                if member.output_shape != expected_output_shape:
                    raise ValueError(
                        "Ensemble model {} has output shape {}; expected {}".format(
                            model_paths[index - 1], member.output_shape, expected_output_shape
                        )
                    )
            inputs = tf.keras.Input(
                shape=expected_input_shape[1:],
                dtype=model.input.dtype,
                name="captcha_rgb",
            )
            outputs = []
            for index, member in enumerate(models, start=1):
                member._name = "text_model_member_{}".format(index)
                outputs.append(member(inputs, training=False))
            model = tf.keras.Model(
                inputs,
                tf.keras.layers.Average(name="mean_character_probabilities")(outputs),
                name="captcha_text_ensemble",
            )
            architecture = "ensemble"
        text_length = int(metadata.get("text_length", model.output_shape[1]))
        for path in model_paths:
            sibling_vocabulary = os.path.join(os.path.dirname(path), "vocab.json")
            if os.path.isfile(sibling_vocabulary):
                with open(sibling_vocabulary, "r", encoding="utf-8") as stream:
                    sibling_metadata = json.load(stream)
                sibling_alphabet = sibling_metadata.get("alphabet")
                sibling_length = sibling_metadata.get("text_length")
                if sibling_alphabet and sibling_alphabet != alphabet:
                    raise ValueError(
                        "Model {} uses a different character order than {}".format(
                            path, vocabulary_path
                        )
                    )
                if sibling_length and int(sibling_length) != text_length:
                    raise ValueError(
                        "Model {} has text length {}, not {}".format(
                            path, sibling_length, text_length
                        )
                    )
        if len(model.output_shape) != 3:
            raise ValueError(
                "Text model must return (batch, length, classes); got {}".format(
                    model.output_shape
                )
            )
        expected_classes = len(alphabet)
        if int(model.output_shape[1]) != text_length:
            raise ValueError(
                "Model output length {} does not match vocabulary length {}".format(
                    model.output_shape[1], text_length
                )
            )
        if int(model.output_shape[2]) != expected_classes:
            raise ValueError(
                "Model has {} output classes but vocabulary has {} characters".format(
                    model.output_shape[2], expected_classes
                )
            )
        return cls(model, alphabet, text_length, architecture=architecture)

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
