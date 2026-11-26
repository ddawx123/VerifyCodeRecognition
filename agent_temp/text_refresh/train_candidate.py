"""Train/evaluate a refreshed text CAPTCHA model with isolated holdouts."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from captcha_solver.text_model import (
    DEFAULT_ALPHABET,
    build_model,
    read_labeled_samples,
)
from captcha_solver.train_text import initialize_compatible_layers


OLD_LABELS = ROOT / "data/text/labels.csv"
NEW_LABELS = ROOT / "data/text_interference_v2/labels.csv"
OUTPUT_DIR = ROOT / "models/text_interference_v2"
BASELINE_MODEL = ROOT / "models/text_before_interference_v2/text_recognizer.keras"
ALPHABET = "2345678ABCDEFGHJKLMNPQRSTUVWXYZ"


def evaluate(model, images, labels, alphabet, name, output_alphabet=None):
    probabilities = model.predict(images, batch_size=32, verbose=0)
    predictions = probabilities.argmax(axis=-1)
    output_alphabet = output_alphabet or alphabet
    expected_texts = ["".join(alphabet[int(idx)] for idx in row) for row in labels]
    predicted_texts = [
        "".join(output_alphabet[int(idx)] for idx in row) for row in predictions
    ]
    char_correct = sum(
        expected_char == predicted_char
        for expected, predicted in zip(expected_texts, predicted_texts)
        for expected_char, predicted_char in zip(expected, predicted)
    )
    exact = np.asarray(
        [expected == predicted for expected, predicted in zip(expected_texts, predicted_texts)]
    )
    char_accuracy = char_correct / (len(labels) * labels.shape[1])
    sequence_accuracy = float(np.mean(exact))
    confidence = float(np.mean(np.max(probabilities, axis=-1)))
    wrong = int(np.sum(~exact))
    result = {
        "name": name,
        "samples": int(len(labels)),
        "character_accuracy": char_accuracy,
        "sequence_accuracy": sequence_accuracy,
        "mean_character_confidence": confidence,
        "wrong_sequences": wrong,
    }
    print(
        "{}: n={}, character={:.3%}, exact={:.3%} ({}/{} wrong), mean-char-confidence={:.3%}".format(
            name,
            len(labels),
            char_accuracy,
            sequence_accuracy,
            wrong,
            len(labels),
            confidence,
        ),
        flush=True,
    )
    if wrong:
        errors = []
        for i in np.flatnonzero(~exact)[:10]:
            errors.append({"expected": expected_texts[i], "predicted": predicted_texts[i]})
        result["examples"] = errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    parser.add_argument("--initial-model")
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be positive")

    import tensorflow as tf

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    old_images, old_labels, old_length = read_labeled_samples(str(OLD_LABELS), ALPHABET)
    new_images, new_labels, new_length = read_labeled_samples(str(NEW_LABELS), ALPHABET)
    if old_length != new_length:
        raise ValueError("Old and new CAPTCHA lengths differ")

    # Reproduce the existing model's original seed-17 split, keeping its old
    # 20% validation set out of candidate training.
    old_order = np.random.RandomState(17).permutation(len(old_images))
    old_validation_count = max(1, int(round(len(old_images) * 0.2)))
    old_validation_idx = old_order[:old_validation_count]
    old_training_idx = old_order[old_validation_count:]

    # Reserve 20% of refreshed images as an untouched final test set and 10%
    # for early stopping; only the remaining 70% enters gradient updates.
    new_order = np.random.RandomState(args.seed).permutation(len(new_images))
    test_count = max(1, int(round(len(new_images) * 0.2)))
    tune_count = max(1, int(round(len(new_images) * 0.1)))
    test_idx = new_order[:test_count]
    tune_idx = new_order[test_count : test_count + tune_count]
    new_training_idx = new_order[test_count + tune_count :]

    baseline = tf.keras.models.load_model(
        str(BASELINE_MODEL), compile=False
    )
    reports = {
        "alphabet": ALPHABET,
        "text_length": new_length,
        "old_total": int(len(old_images)),
        "old_train": int(len(old_training_idx)),
        "old_holdout": int(len(old_validation_idx)),
        "new_total": int(len(new_images)),
        "new_train": int(len(new_training_idx)),
        "new_tuning": int(len(tune_idx)),
        "new_test": int(len(test_idx)),
        "seed": args.seed,
        "baseline": {
            "new_test": evaluate(
                baseline,
                new_images[test_idx],
                new_labels[test_idx],
                ALPHABET,
                "baseline / new test",
                output_alphabet=DEFAULT_ALPHABET,
            ),
            "old_holdout": evaluate(
                baseline,
                old_images[old_validation_idx],
                old_labels[old_validation_idx],
                ALPHABET,
                "baseline / old holdout",
                output_alphabet=DEFAULT_ALPHABET,
            ),
        },
    }

    train_images = np.concatenate(
        (old_images[old_training_idx], new_images[new_training_idx]), axis=0
    )
    train_labels = np.concatenate(
        (old_labels[old_training_idx], new_labels[new_training_idx]), axis=0
    )
    order = np.random.RandomState(args.seed).permutation(len(train_images))
    training = tf.data.Dataset.from_tensor_slices(
        (train_images[order], train_labels[order])
    ).shuffle(len(order), seed=args.seed, reshuffle_each_iteration=True)
    training = training.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    tuning = tf.data.Dataset.from_tensor_slices(
        (new_images[tune_idx], new_labels[tune_idx])
    ).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    print("TensorFlow visible GPUs: {}".format(tf.config.list_physical_devices("GPU")), flush=True)
    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 1e-4 if args.initial_model else 1e-3
    print(
        "Training {} on {} images ({} old + {} refreshed); validation={}, untouched new test={}, old holdout={}, lr={}.".format(
            "with transferred weights" if args.initial_model else "from scratch",
            len(train_images),
            len(old_training_idx),
            len(new_training_idx),
            len(tune_idx),
            len(test_idx),
            len(old_validation_idx),
            learning_rate,
        ),
        flush=True,
    )
    model = build_model(len(ALPHABET), new_length, learning_rate=learning_rate)
    initialized_layers, skipped_layers = [], []
    if args.initial_model:
        initialized_layers, skipped_layers = initialize_compatible_layers(
            model, args.initial_model, ALPHABET
        )
        print(
            "Initialized layers: {}; skipped: {}".format(initialized_layers, skipped_layers),
            flush=True,
        )
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, min_delta=1e-4, restore_best_weights=True, verbose=1
        ),
    ]
    start = time.time()
    history = model.fit(
        training,
        validation_data=tuning,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )
    training_seconds = time.time() - start

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "text_recognizer.keras"
    vocab_path = output_dir / "vocab.json"
    model.save(str(model_path))
    vocab_path.write_text(
        json.dumps(
            {
                "alphabet": ALPHABET,
                "text_length": new_length,
                "image_width": 320,
                "image_height": 112,
                "training_samples": int(len(train_images)),
                "validation_samples": int(len(tune_idx)),
                "validation_kind": "refreshed_interference_tuning_split",
                "seed": args.seed,
                "initial_model": args.initial_model,
                "initialized_layers": initialized_layers,
                "skipped_layers": skipped_layers,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    reports["candidate"] = {
        "kind": "fine_tuned" if args.initial_model else "from_scratch",
        "epochs_completed": len(history.history["loss"]),
        "best_val_loss": float(min(history.history["val_loss"])),
        "training_seconds": training_seconds,
        "model_path": str(model_path),
        "vocab_path": str(vocab_path),
        "initial_model": args.initial_model,
        "initialized_layers": initialized_layers,
        "skipped_layers": skipped_layers,
        "new_test": evaluate(
            model, new_images[test_idx], new_labels[test_idx], ALPHABET, "candidate / new test"
        ),
        "old_holdout": evaluate(
            model,
            old_images[old_validation_idx],
            old_labels[old_validation_idx],
            ALPHABET,
            "candidate / old holdout",
        ),
    }
    report_path = output_dir / "evaluation.json"
    report_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved candidate: {}".format(model_path), flush=True)
    print("Saved evaluation: {}".format(report_path), flush=True)


if __name__ == "__main__":
    main()
