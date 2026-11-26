"""Train the fixed-length CNN from a manually labeled CSV."""

import argparse
import json
import os
import time

import numpy as np

from captcha_solver.text_model import (
    DEFAULT_ALPHABET,
    build_model,
    read_labeled_samples,
)


def initialize_compatible_layers(model, initial_model: str, alphabet: str):
    """Copy shape-compatible layers, protecting the output head's character order."""
    import tensorflow as tf

    source = tf.keras.models.load_model(initial_model, compile=False)
    source_layers = [layer for layer in source.layers if layer.get_weights()]
    target_layers = [layer for layer in model.layers if layer.get_weights()]
    source_alphabet = None
    source_vocab_path = os.path.join(os.path.dirname(initial_model), "vocab.json")
    if os.path.isfile(source_vocab_path):
        with open(source_vocab_path, "r", encoding="utf-8") as stream:
            source_alphabet = json.load(stream).get("alphabet")

    initialized_layers = []
    skipped_layers = []
    for index, target_layer in enumerate(target_layers):
        if index >= len(source_layers):
            skipped_layers.append(target_layer.name)
            continue
        source_weights = source_layers[index].get_weights()
        target_weights = target_layer.get_weights()
        is_classifier_head = index == len(target_layers) - 1
        if is_classifier_head and source_alphabet != alphabet:
            skipped_layers.append(target_layer.name)
            continue
        compatible = (
            type(source_layers[index]) is type(target_layer)
            and len(source_weights) == len(target_weights)
            and all(
                source_weight.shape == target_weight.shape
                for source_weight, target_weight in zip(source_weights, target_weights)
            )
        )
        if compatible:
            target_layer.set_weights(source_weights)
            initialized_layers.append(target_layer.name)
        else:
            skipped_layers.append(target_layer.name)
    if not initialized_layers:
        raise ValueError("No compatible weights found in {}".format(initial_model))
    return initialized_layers, skipped_layers


def train(
    labels_csv: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    validation_fraction: float,
    seed: int,
    alphabet: str = DEFAULT_ALPHABET,
    test_fraction: float = 0.0,
    initial_model: str = None,
    learning_rate: float = None,
    test_labels_csv: str = None,
) -> dict:
    import tensorflow as tf

    tf.random.set_seed(seed)
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("alphabet must be non-empty and contain unique characters")
    images, labels, text_length = read_labeled_samples(labels_csv, alphabet)
    external_test_images = None
    external_test_labels = None
    if test_labels_csv:
        if test_fraction:
            raise ValueError("Use either test_fraction or test_labels_csv, not both")
        external_test_images, external_test_labels, external_length = read_labeled_samples(
            test_labels_csv, alphabet
        )
        if external_length != text_length:
            raise ValueError(
                "Training length {} does not match external test length {}".format(
                    text_length, external_length
                )
            )
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not 0.0 <= test_fraction < 1.0 or validation_fraction + test_fraction >= 1.0:
        raise ValueError("test_fraction must be non-negative and validation + test must be below 1")
    if len(images) < 2 + int(test_fraction > 0.0):
        raise ValueError("Not enough labeled samples for the requested data splits")

    order = np.random.RandomState(seed).permutation(len(images))
    validation_count = max(1, int(round(len(images) * validation_fraction)))
    test_count = int(round(len(images) * test_fraction)) if test_fraction else 0
    if test_fraction and test_count == 0:
        test_count = 1
    if validation_count + test_count >= len(images):
        raise ValueError("Validation and test splits leave no samples for training")
    test_indices = order[:test_count]
    validation_indices = order[test_count : test_count + validation_count]
    training_indices = order[test_count + validation_count :]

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
        "Training on {} labeled images; validating on {}; testing on {}; sequence length {}.".format(
            len(training_indices),
            len(validation_indices),
            len(external_test_labels) if external_test_labels is not None else len(test_indices),
            text_length,
        )
    )

    if learning_rate is None:
        learning_rate = 1e-4 if initial_model else 1e-3
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    model = build_model(len(alphabet), text_length, learning_rate=learning_rate)
    initialized_layers = []
    skipped_layers = []
    if initial_model:
        initialized_layers, skipped_layers = initialize_compatible_layers(
            model, initial_model, alphabet
        )
        print(
            "Initialized {} layers from {}; skipped {}.".format(
                len(initialized_layers), initial_model, skipped_layers
            )
        )

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_sequence_accuracy",
            mode="max",
            patience=20,
            min_delta=0.0,
            restore_best_weights=True,
            verbose=1,
        ),
    ]
    start_time = time.time()
    history = model.fit(
        training,
        validation_data=validation,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    training_seconds = time.time() - start_time

    def measure(eval_images, eval_labels):
        if len(eval_labels) == 0:
            return None
        probabilities = model.predict(eval_images, batch_size=batch_size, verbose=0)
        predictions = probabilities.argmax(axis=-1)
        character_accuracy = float(np.mean(predictions == eval_labels))
        sequence_accuracy = float(np.mean(np.all(predictions == eval_labels, axis=1)))
        return {
            "samples": int(len(eval_labels)),
            "character_accuracy": character_accuracy,
            "sequence_accuracy": sequence_accuracy,
        }

    validation_metrics = measure(images[validation_indices], labels[validation_indices])
    if external_test_labels is not None:
        test_metrics = measure(external_test_images, external_test_labels)
        test_kind = "external_labels_csv"
        test_sample_count = len(external_test_labels)
    else:
        test_metrics = measure(images[test_indices], labels[test_indices])
        test_kind = "random_split" if len(test_indices) else None
        test_sample_count = len(test_indices)

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "text_recognizer.keras")
    vocabulary_path = os.path.join(output_dir, "vocab.json")
    model.save(model_path)
    with open(vocabulary_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "alphabet": alphabet,
                "text_length": text_length,
                "image_width": 320,
                "image_height": 112,
                "architecture": "fixed",
                "training_samples": len(training_indices),
                "validation_samples": len(validation_indices),
                "test_samples": test_sample_count,
                "test_kind": test_kind,
                "seed": seed,
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    print("Saved model: {}".format(model_path))
    print("Saved vocabulary: {}".format(vocabulary_path))
    best_epoch = int(np.argmax(history.history["val_sequence_accuracy"]) + 1)
    best_validation_loss = float(history.history["val_loss"][best_epoch - 1])
    metrics = {
        "architecture": "fixed",
        "alphabet": alphabet,
        "text_length": text_length,
        "training_samples": int(len(training_indices)),
        "validation_samples": int(len(validation_indices)),
        "test_samples": int(test_sample_count),
        "test_kind": test_kind,
        "epochs_requested": int(epochs),
        "epochs_completed": int(len(history.history["loss"])),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_validation_loss),
        "best_validation_sequence_accuracy": float(
            history.history["val_sequence_accuracy"][best_epoch - 1]
        ),
        "validation": validation_metrics,
        "test": test_metrics,
        "training_seconds": training_seconds,
        "learning_rate": float(learning_rate),
        "initial_model": initial_model,
        "test_labels_csv": test_labels_csv,
        "initialized_layers": initialized_layers,
        "skipped_layers": skipped_layers,
        "seed": int(seed),
    }
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Validation metrics: {}".format(validation_metrics))
    if test_metrics is not None:
        print("Independent test metrics: {}".format(test_metrics))
    print("Saved metrics: {}".format(metrics_path))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/text/labels.csv")
    parser.add_argument("--output", default="models/text")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.0,
        help="Reserve this fraction as an untouched final test split",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--alphabet",
        default=DEFAULT_ALPHABET,
        help="Characters allowed in labels (default: digits and uppercase A-Z)",
    )
    parser.add_argument(
        "--initial-model",
        help="Optional model to initialize compatible layers from (fine-tuning)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate; defaults to 1e-4 when fine-tuning, otherwise 1e-3",
    )
    parser.add_argument(
        "--test-labels",
        help="Optional external labels.csv used only for final evaluation",
    )
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be greater than zero")
    train(
        args.labels,
        args.output,
        args.epochs,
        args.batch_size,
        args.validation_fraction,
        args.seed,
        args.alphabet,
        args.test_fraction,
        args.initial_model,
        args.learning_rate,
        args.test_labels,
    )


if __name__ == "__main__":
    main()
