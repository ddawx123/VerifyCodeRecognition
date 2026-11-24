"""Train and evaluate a CNN that selects the upright Hough rotation candidate."""

import argparse
import csv
import json
import os
import random

import cv2
import numpy as np

from captcha_solver.rotate_model import (
    DEFAULT_ROTATE_MODEL,
    ROTATE_CLASS_COUNT,
    ROTATE_IMAGE_SIZE,
    build_rotation_classifier,
    candidate_orientation_classes,
    circular_distance_deg,
    prepare_candidate_views,
)
from captcha_solver.vision import estimate_rotation_candidates


def _load_rows(labels_path):
    with open(labels_path, "r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No labeled rotation images found in {}".format(labels_path))
    return rows


def _perceptual_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low_frequency = cv2.dct(resized)[:8, :8].flatten()
    median = float(np.median(low_frequency[1:]))
    fingerprint = 0
    for value in low_frequency[1:]:
        fingerprint = (fingerprint << 1) | int(float(value) > median)
    return fingerprint


def _hamming_distance(left, right):
    return bin(int(left) ^ int(right)).count("1")


def _assign_source_groups(fingerprints, maximum_distance):
    count = len(fingerprints)
    parents = list(range(count))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for right in range(count):
        for left in range(right):
            if _hamming_distance(fingerprints[left], fingerprints[right]) <= maximum_distance:
                union(left, right)
    roots = {}
    groups = []
    for index in range(count):
        root = find(index)
        if root not in roots:
            roots[root] = len(roots)
        groups.append(roots[root])
    return groups


def _split_groups(groups, validation_fraction, seed):
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        raise ValueError(
            "Fewer than two distinct source-image groups were found; collect more varied rotation images"
        )
    random.Random(seed).shuffle(unique_groups)
    target_count = max(1, int(round(len(groups) * validation_fraction)))
    validation_groups = set()
    validation_count = 0
    for group in unique_groups:
        if len(validation_groups) == len(unique_groups) - 1:
            break
        validation_groups.add(group)
        validation_count += sum(value == group for value in groups)
        if validation_count >= target_count:
            break
    train_indices = [index for index, group in enumerate(groups) if group not in validation_groups]
    validation_indices = [index for index, group in enumerate(groups) if group in validation_groups]
    if not train_indices or not validation_indices:
        raise ValueError("Could not create non-empty grouped train and validation splits")
    return train_indices, validation_indices, len(unique_groups)


def _prepare_dataset(labels_path, candidate_tolerance, phash_distance):
    rows = _load_rows(labels_path)
    samples = []
    fingerprints = []
    candidate_hits = 0
    candidate_errors = []
    failures = []

    for line_number, row in enumerate(rows, start=2):
        image_path = os.path.join(os.path.dirname(labels_path), row["filename"])
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not read image on labels.csv line {}".format(line_number))
        correction = float(row["correction"])
        try:
            estimate = estimate_rotation_candidates(image, max_correction_deg=359.9)
            correct_index, classes, candidate_error = candidate_orientation_classes(
                estimate.all_correction_candidates_deg,
                correction,
                tolerance_deg=candidate_tolerance,
            )
        except ValueError as exc:
            failures.append((row["filename"], str(exc)))
            continue

        candidate_hits += 1
        candidate_errors.append(candidate_error)
        candidates = estimate.all_correction_candidates_deg
        views = prepare_candidate_views(image, candidates)
        canonical = prepare_candidate_views(image, [correction], image_size=32)[0]
        fingerprints.append(_perceptual_hash(canonical))
        samples.append(
            {
                "filename": row["filename"],
                "correction": correction,
                "candidates": candidates,
                "correct_index": correct_index,
                "classes": classes,
                "views": views,
                "hough_confidence": estimate.confidence,
            }
        )

    if not samples:
        raise ValueError("Hough candidate generation failed for every labeled image")
    groups = _assign_source_groups(fingerprints, phash_distance)
    return rows, samples, groups, candidate_hits, candidate_errors, failures


def _stack_split(samples, indices):
    images = np.concatenate([samples[index]["views"] for index in indices], axis=0)
    labels = np.concatenate(
        [np.asarray(samples[index]["classes"], dtype=np.int32) for index in indices], axis=0
    )
    return images, labels


def _candidate_metrics(model, samples, indices, confidence_thresholds):
    selected_images = np.concatenate([samples[index]["views"] for index in indices], axis=0)
    probabilities = model.predict(selected_images, verbose=0)
    probabilities = np.asarray(probabilities).reshape(len(indices), ROTATE_CLASS_COUNT, ROTATE_CLASS_COUNT)
    rows = []
    per_view_correct = 0
    per_view_count = 0

    for local_index, sample_index in enumerate(indices):
        sample = samples[sample_index]
        probs = probabilities[local_index]
        predicted_classes = np.argmax(probs, axis=1)
        per_view_correct += int(np.sum(predicted_classes == np.asarray(sample["classes"])))
        per_view_count += ROTATE_CLASS_COUNT
        upright_scores = probs[:, 0]
        valid_indices = [
            index
            for index, value in enumerate(sample["candidates"])
            if float(value) <= 300.0
        ]
        ranked = sorted(valid_indices, key=lambda index: float(upright_scores[index]), reverse=True)
        best_index = ranked[0]
        second_score = float(upright_scores[ranked[1]]) if len(ranked) > 1 else 0.0
        confidence = max(0.0, float(upright_scores[best_index]) - second_score)
        selected_angle = float(sample["candidates"][best_index])
        angle_error = circular_distance_deg(selected_angle, sample["correction"])
        rows.append(
            {
                "filename": sample["filename"],
                "target_correction": sample["correction"],
                "predicted_correction": selected_angle,
                "angle_error": angle_error,
                "confidence": confidence,
                "selected_correct_candidate": best_index == sample["correct_index"],
                "hough_confidence": sample["hough_confidence"],
            }
        )

    errors = np.asarray([row["angle_error"] for row in rows], dtype=np.float32)
    exact_candidates = sum(row["selected_correct_candidate"] for row in rows)
    metrics = {
        "sample_count": len(rows),
        "per_view_accuracy": per_view_correct / float(max(1, per_view_count)),
        "candidate_selection_accuracy": exact_candidates / float(len(rows)),
        "angle_mae_deg": float(np.mean(errors)),
        "angle_p95_deg": float(np.percentile(errors, 95)),
        "within_3deg": float(np.mean(errors <= 3.0)),
        "within_5deg": float(np.mean(errors <= 5.0)),
        "confidence_thresholds": {},
    }
    for threshold in confidence_thresholds:
        accepted = [row for row in rows if row["confidence"] >= threshold]
        metrics["confidence_thresholds"][str(threshold)] = {
            "coverage": len(accepted) / float(len(rows)),
            "within_3deg": (
                sum(row["angle_error"] <= 3.0 for row in accepted) / float(len(accepted))
                if accepted
                else 0.0
            ),
            "within_5deg": (
                sum(row["angle_error"] <= 5.0 for row in accepted) / float(len(accepted))
                if accepted
                else 0.0
            ),
        }
    return metrics, rows


def train(
    labels_path,
    output_model,
    epochs,
    batch_size,
    validation_fraction,
    seed,
    candidate_tolerance,
    phash_distance,
):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    all_rows, samples, groups, candidate_hits, candidate_errors, failures = _prepare_dataset(
        labels_path, candidate_tolerance, phash_distance
    )
    train_indices, validation_indices, source_group_count = _split_groups(
        groups, validation_fraction, seed
    )
    train_images, train_labels = _stack_split(samples, train_indices)
    validation_images, validation_labels = _stack_split(samples, validation_indices)

    print(
        "Labeled images: {}; Hough candidate coverage: {}/{} ({:.1%}); source groups: {}.".format(
            len(all_rows), candidate_hits, len(all_rows), candidate_hits / float(len(all_rows)),
            source_group_count,
        )
    )
    print(
        "Training on {} source images ({} candidate views); validating on {} source images ({} views).".format(
            len(train_indices), len(train_labels), len(validation_indices), len(validation_labels)
        )
    )
    print(
        "Hough candidate error: mean={:.2f}°, max={:.2f}°; excluded {} images.".format(
            float(np.mean(candidate_errors)),
            float(np.max(candidate_errors)),
            len(failures),
        )
    )

    model = build_rotation_classifier()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True, mode="max"
        )
    ]
    history = model.fit(
        train_images,
        train_labels,
        validation_data=(validation_images, validation_labels),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
        shuffle=True,
    )

    os.makedirs(os.path.dirname(output_model) or ".", exist_ok=True)
    model.save(output_model)
    metrics, validation_predictions = _candidate_metrics(
        model,
        samples,
        validation_indices,
        confidence_thresholds=(0.10, 0.15, 0.20, 0.25, 0.30, 0.40),
    )
    metrics.update(
        {
            "labels_csv": os.path.abspath(labels_path),
            "model_path": os.path.abspath(output_model),
            "labeled_images": len(all_rows),
            "candidate_supported_images": candidate_hits,
            "candidate_excluded_images": len(failures),
            "source_groups": source_group_count,
            "train_source_images": len(train_indices),
            "validation_source_images": len(validation_indices),
            "candidate_tolerance_deg": candidate_tolerance,
            "phash_distance": phash_distance,
            "epochs_completed": len(history.history.get("loss", [])),
            "image_size": ROTATE_IMAGE_SIZE,
        }
    )
    metrics_path = os.path.join(os.path.dirname(output_model) or ".", "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2)
    predictions_path = os.path.join(os.path.dirname(output_model) or ".", "validation_predictions.csv")
    with open(predictions_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(validation_predictions[0].keys()))
        writer.writeheader()
        writer.writerows(validation_predictions)

    print("Validation metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("Saved model to {}".format(output_model))
    print("Saved metrics to {}".format(metrics_path))
    print("Saved validation predictions to {}".format(predictions_path))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/rotate/labels.csv")
    parser.add_argument("--output-model", default=DEFAULT_ROTATE_MODEL)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-tolerance", type=float, default=5.0)
    parser.add_argument("--phash-distance", type=int, default=6)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be greater than zero")
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1")
    if args.candidate_tolerance < 0:
        parser.error("--candidate-tolerance cannot be negative")
    if not 0 <= args.phash_distance <= 64:
        parser.error("--phash-distance must be between 0 and 64")
    train(
        args.labels,
        args.output_model,
        args.epochs,
        args.batch_size,
        args.validation_fraction,
        args.seed,
        args.candidate_tolerance,
        args.phash_distance,
    )


if __name__ == "__main__":
    main()
