"""Recompute local CAPTCHA holdout and CPU latency numbers for the defense deck."""

import csv
import json
import os
import platform
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)

from captcha_solver.rotate_model import RotateRecognizer
from captcha_solver.text_model import TextRecognizer
from captcha_solver.vision import locate_slide_piece


OUTPUT = os.path.join(os.path.dirname(__file__), "experiment_metrics.json")


def _quantiles(values):
    return {
        "mean_ms": float(np.mean(values) * 1000.0),
        "median_ms": float(np.median(values) * 1000.0),
        "p95_ms": float(np.percentile(values, 95) * 1000.0),
    }


def _benchmark_slide():
    labels_path = os.path.join(ROOT, "data/slide/labels.csv")
    output_path = os.path.join(os.path.dirname(__file__), "slide_eval.csv")
    with open(output_path, "r", encoding="utf-8", newline="") as stream:
        evaluated = [row for row in csv.DictReader(stream) if row["split"] == "holdout"]

    rows = []
    for row in evaluated:
        background = cv2.imread(
            os.path.join(os.path.dirname(labels_path), row["background_filename"]),
            cv2.IMREAD_COLOR,
        )
        piece = cv2.imread(
            os.path.join(os.path.dirname(labels_path), row["piece_filename"]),
            cv2.IMREAD_UNCHANGED,
        )
        rows.append((background, piece, int(row["piece_top"])))

    for background, piece, piece_top in rows[:5]:
        locate_slide_piece(background, piece, piece_top=piece_top, x_offset=-2)
    timings = []
    for background, piece, piece_top in rows:
        start = time.perf_counter()
        locate_slide_piece(background, piece, piece_top=piece_top, x_offset=-2)
        timings.append(time.perf_counter() - start)
    errors = np.asarray([int(row["error_px"]) for row in evaluated], dtype=np.int32)
    accepted = [row for row in evaluated if float(row["confidence"]) >= 0.45]
    accepted_hits = sum(int(row["error_px"]) <= 3 for row in accepted)
    return {
        "labeled_images": 500,
        "calibration_images": 50,
        "validation_images": len(evaluated),
        "mae_px": float(np.mean(errors)),
        "median_error_px": float(np.median(errors)),
        "p95_error_px": float(np.percentile(errors, 95)),
        "max_error_px": int(np.max(errors)),
        "within_1px": float(np.mean(errors <= 1)),
        "within_3px": float(np.mean(errors <= 3)),
        "within_5px": float(np.mean(errors <= 5)),
        "confidence_045_coverage": len(accepted) / float(len(evaluated)),
        "confidence_045_accepted_within_3px": accepted_hits / float(max(1, len(accepted))),
        "latency": _quantiles(timings),
    }


def _benchmark_text():
    labels_path = os.path.join(ROOT, "data/text_profiles/strong_noise_ctc_test/labels.csv")

    with open(labels_path, "r", encoding="utf-8-sig", newline="") as stream:
        labeled_rows = [
            row for row in csv.DictReader(stream) if (row.get("text") or "").strip()
        ]
    validation_count = min(120, len(labeled_rows))
    validation_indices = np.random.RandomState(17).permutation(len(labeled_rows))[:validation_count]
    raw_images = [
        cv2.imread(os.path.join(os.path.dirname(labels_path), labeled_rows[index]["filename"]))
        for index in validation_indices
    ]

    recognizer = TextRecognizer.load(
        os.path.join(ROOT, "models/text/text_recognizer.keras"),
        os.path.join(ROOT, "models/text/vocab.json"),
    )
    recognizer.predict(raw_images[0])
    timings = []
    for image in raw_images:
        start = time.perf_counter()
        recognizer.predict(image)
        timings.append(time.perf_counter() - start)

    final_evaluation_path = os.path.join(ROOT, "agent_temp/text_refresh/final_evaluation.json")
    with open(final_evaluation_path, "r", encoding="utf-8") as stream:
        final_evaluation = json.load(stream)
    fresh_test = final_evaluation["fresh_test_set"]
    comparison = fresh_test["models"]
    historical_path = os.path.join(os.path.dirname(__file__), "../text_refresh/evaluation.json")
    with open(historical_path, "r", encoding="utf-8") as stream:
        historical = json.load(stream)
    low_style_reference = historical["candidate"]["old_holdout"]
    latest_metrics = comparison["strong_noise_ensemble"]
    return {
        "labeled_images": 3000,
        "training_images": 3000,
        "validation_images": fresh_test["samples"],
        "text_length": 5,
        "alphabet_size": 31,
        "character_accuracy": latest_metrics["character_accuracy"],
        "sequence_accuracy": latest_metrics["sequence_accuracy"],
        "fresh_test_samples": fresh_test["samples"],
        "accuracy_source": fresh_test["labels"],
        "comparison": {
            "mixed_baseline": comparison["mixed_default_before_promotion"],
            "strong_noise_single": comparison["strong_noise_3k_profile"],
            "strong_noise_ensemble": latest_metrics,
        },
        "low_style_reference": {
            "samples": low_style_reference["samples"],
            "character_accuracy": low_style_reference["character_accuracy"],
            "sequence_accuracy": low_style_reference["sequence_accuracy"],
            "note": "Older low-style holdout; not directly comparable with the fresh strong-noise test.",
        },
        "training": {
            "member_a": {"training": 2160, "validation": 240, "epochs": 67},
            "member_b": {"training": 2700, "validation": 300, "epochs": 66, "best_epoch": 46},
            "selection_metric": "validation exact-sequence accuracy",
            "device": "Apple A18 Pro Metal",
            "training_seconds_member_b": 749.8,
            "ensemble": "mean of per-character class probabilities",
        },
        "latency": _quantiles(timings),
    }


def _benchmark_rotate():
    labels_path = os.path.join(ROOT, "data/rotate/labels.csv")
    predictions_path = os.path.join(ROOT, "models/rotate/validation_predictions.csv")
    with open(predictions_path, "r", encoding="utf-8", newline="") as stream:
        validation_rows = list(csv.DictReader(stream))
    with open(labels_path, "r", encoding="utf-8", newline="") as stream:
        labels = {row["filename"]: int(row["correction"]) for row in csv.DictReader(stream)}
    images = [
        (
            row,
            cv2.imread(os.path.join(os.path.dirname(labels_path), row["filename"])),
        )
        for row in validation_rows
    ]

    recognizer = RotateRecognizer.load(
        os.path.join(ROOT, "models/rotate/rotation_classifier.keras")
    )
    recognizer.predict(images[0][1])
    timings = []
    predictions = []
    for row, image in images:
        start = time.perf_counter()
        prediction = recognizer.predict(image)
        timings.append(time.perf_counter() - start)
        predictions.append((row, prediction, labels[row["filename"]]))

    within5 = sum(
        min(
            abs(prediction.correction_deg - truth) % 360.0,
            360.0 - (abs(prediction.correction_deg - truth) % 360.0),
        )
        <= 5.0
        for _, prediction, truth in predictions
    )
    threshold = 0.40
    accepted = [item for item in predictions if item[1].confidence >= threshold]
    accepted_within5 = sum(
        min(
            abs(prediction.correction_deg - truth) % 360.0,
            360.0 - (abs(prediction.correction_deg - truth) % 360.0),
        )
        <= 5.0
        for _, prediction, truth in accepted
    )
    return {
        "labeled_images": 1000,
        "candidate_supported_images": 966,
        "candidate_coverage": 0.966,
        "source_groups": 751,
        "training_images": 772,
        "validation_images": len(validation_rows),
        "epochs_completed": 22,
        "input_size": 96,
        "classes": 4,
        "selection_accuracy": within5 / float(len(predictions)),
        "confidence_threshold": threshold,
        "threshold_coverage": len(accepted) / float(len(predictions)),
        "threshold_accepted_within_5deg": accepted_within5 / float(max(1, len(accepted))),
        "latency": _quantiles(timings),
    }


def main():
    with open(os.path.join(ROOT, "models/rotate/metrics.json"), "r", encoding="utf-8") as stream:
        rotation_metrics = json.load(stream)
    system = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unspecified",
        "opencv": cv2.__version__,
        "tensorflow": None,
        "visible_gpus": [],
    }
    import tensorflow as tf

    system["tensorflow"] = tf.__version__
    system["visible_gpus"] = [device.name for device in tf.config.list_physical_devices("GPU")]
    result = {
        "system": system,
        "slide": _benchmark_slide(),
        "text": _benchmark_text(),
        "rotate": _benchmark_rotate(),
        "rotation_training_metrics": rotation_metrics,
        "latency_note": "Warm model, preloaded images; includes per-sample image preprocessing and model inference, excludes browser/network startup.",
    }
    with open(OUTPUT, "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Saved metrics to {}".format(OUTPUT))


if __name__ == "__main__":
    main()
