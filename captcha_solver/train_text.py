"""Train the fixed-length CNN from a manually labeled CSV."""

import argparse
import json
import os

import numpy as np

from captcha_solver.text_model import (
    DEFAULT_ALPHABET,
    build_model,
    read_labeled_samples,
)


def train(
    labels_csv: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    validation_fraction: float,
    seed: int,
) -> None:
    import tensorflow as tf

    tf.random.set_seed(seed)
    images, labels, text_length = read_labeled_samples(labels_csv, DEFAULT_ALPHABET)
    if len(images) < 2:
        raise ValueError("At least two labeled samples are needed for a train/validation split")

    order = np.random.RandomState(seed).permutation(len(images))
    validation_count = max(1, int(round(len(images) * validation_fraction)))
    validation_count = min(validation_count, len(images) - 1)
    validation_indices = order[:validation_count]
    training_indices = order[validation_count:]

    training = tf.data.Dataset.from_tensor_slices(
        (images[training_indices], labels[training_indices])
    )
    training = training.shuffle(len(training_indices), seed=seed, reshuffle_each_iteration=True)
    training = training.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    validation = tf.data.Dataset.from_tensor_slices(
        (images[validation_indices], labels[validation_indices])
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    devices = tf.config.list_physical_devices("GPU")
    print("TensorFlow visible GPUs: {}".format([device.name for device in devices]))
    print(
        "Training on {} labeled images; validating on {}; sequence length {}.".format(
            len(training_indices), len(validation_indices), text_length
        )
    )

    model = build_model(len(DEFAULT_ALPHABET), text_length)
    model.fit(
        training,
        validation_data=validation,
        epochs=epochs,
        verbose=1,
    )

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "text_recognizer.keras")
    vocabulary_path = os.path.join(output_dir, "vocab.json")
    model.save(model_path)
    with open(vocabulary_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "alphabet": DEFAULT_ALPHABET,
                "text_length": text_length,
                "image_width": 320,
                "image_height": 112,
                "training_samples": len(training_indices),
                "validation_samples": len(validation_indices),
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    print("Saved model: {}".format(model_path))
    print("Saved vocabulary: {}".format(vocabulary_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/text/labels.csv")
    parser.add_argument("--output", default="models/text")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be greater than zero")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1")
    train(
        args.labels,
        args.output,
        args.epochs,
        args.batch_size,
        args.validation_fraction,
        args.seed,
    )


if __name__ == "__main__":
    main()
