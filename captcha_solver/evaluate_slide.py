"""Evaluate OpenCV slide matching against labels from the local dataset API."""

import argparse
import csv
import os

import cv2
import numpy as np

from captcha_solver.vision import SLIDE_X_OFFSET, locate_slide_piece


def _read_rows(labels_path):
    with open(labels_path, "r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No labeled slide samples found in {}".format(labels_path))
    return rows


def evaluate(labels_path, output_path, y_tolerance, min_score, calibration_count, x_offset):
    rows = _read_rows(labels_path)
    if calibration_count < 0 or calibration_count >= len(rows):
        raise ValueError("Calibration count must be between 0 and the sample count minus one")
    predictions = []
    for line_number, row in enumerate(rows, start=2):
        background_path = os.path.join(os.path.dirname(labels_path), row["background_filename"])
        piece_path = os.path.join(os.path.dirname(labels_path), row["piece_filename"])
        background = cv2.imread(background_path, cv2.IMREAD_COLOR)
        piece = cv2.imread(piece_path, cv2.IMREAD_UNCHANGED)
        if background is None or piece is None:
            raise ValueError("Could not read the slide images on labels.csv line {}".format(line_number))
        target_x = int(row["target_x"])
        piece_top = int(row["piece_top"])
        estimate = locate_slide_piece(
            background,
            piece,
            piece_top=piece_top,
            y_tolerance=y_tolerance,
            x_offset=0,
        )
        predictions.append(
            {
                "background_filename": row["background_filename"],
                "piece_filename": row["piece_filename"],
                "target_x": target_x,
                "raw_predicted_x": estimate.x,
                "predicted_x": None,
                "applied_x_offset": None,
                "error_px": None,
                "signed_error_px": None,
                "split": None,
                "piece_top": piece_top,
                "score": estimate.score,
                "alternate_score": estimate.alternate_score,
                "confidence": estimate.confidence,
            }
        )

    if calibration_count:
        calibration_bias = float(
            np.median(
                [
                    row["raw_predicted_x"] - row["target_x"]
                    for row in predictions[:calibration_count]
                ]
            )
        )
        applied_offset = -int(round(calibration_bias))
        print(
            "Calibrated x offset from {} samples: median bias={:.1f}px, correction={}px.".format(
                calibration_count, calibration_bias, applied_offset
            )
        )
        evaluation_rows = predictions[calibration_count:]
    else:
        applied_offset = int(x_offset)
        evaluation_rows = predictions
        print("Using configured x offset: {}px.".format(applied_offset))

    for index, row in enumerate(predictions):
        row["applied_x_offset"] = applied_offset
        row["predicted_x"] = max(0, row["raw_predicted_x"] + applied_offset)
        row["signed_error_px"] = row["predicted_x"] - row["target_x"]
        row["error_px"] = abs(row["signed_error_px"])
        row["split"] = "calibration" if index < calibration_count else "holdout"

    errors = np.asarray([row["error_px"] for row in evaluation_rows], dtype=np.float32)
    print(
        "Evaluated {} holdout slide pairs (OpenCV baseline; no model fitting).".format(
            len(evaluation_rows)
        )
    )
    print(
        "x error: MAE={:.2f}px, median={:.1f}px, P95={:.1f}px, max={:.1f}px".format(
            float(np.mean(errors)),
            float(np.median(errors)),
            float(np.percentile(errors, 95)),
            float(np.max(errors)),
        )
    )
    for tolerance in (1, 3, 5):
        hit_rate = float(np.mean(errors <= tolerance))
        print("within ±{}px: {:.1%}".format(tolerance, hit_rate))

    print("Confidence coverage / accepted accuracy:")
    for threshold in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        accepted = [
            row
            for row in evaluation_rows
            if row["score"] >= min_score and row["confidence"] >= threshold
        ]
        coverage = len(accepted) / float(len(evaluation_rows))
        hit_rate = (
            sum(row["error_px"] <= 3 for row in accepted) / float(len(accepted))
            if accepted
            else 0.0
        )
        print(
            "  confidence≥{:.2f}: coverage={:.1%}, accepted ±3px={:.1%} ({}/{})".format(
                threshold, coverage, hit_rate, len(accepted), len(evaluation_rows)
            )
        )

    largest_errors = sorted(evaluation_rows, key=lambda row: row["error_px"], reverse=True)
    print("Largest errors (error, target, predicted, confidence):")
    for row in largest_errors[: min(10, len(largest_errors))]:
        print(
            "  {}px, {}, {}, {:.3f}".format(
                row["error_px"], row["target_x"], row["predicted_x"], row["confidence"]
            )
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = list(predictions[0].keys())
    with open(output_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)
    print("Per-sample predictions saved to {}".format(output_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/slide/labels.csv")
    parser.add_argument("--output", default="data/slide/evaluation.csv")
    parser.add_argument("--y-tolerance", type=int, default=2)
    parser.add_argument("--min-score", type=float, default=0.15)
    parser.add_argument("--calibration-count", type=int, default=50)
    parser.add_argument("--x-offset", type=int, default=SLIDE_X_OFFSET)
    args = parser.parse_args()
    if args.y_tolerance < 0:
        parser.error("--y-tolerance cannot be negative")
    if not 0.0 <= args.min_score <= 1.0:
        parser.error("--min-score must be between 0 and 1")
    evaluate(
        args.labels,
        args.output,
        args.y_tolerance,
        args.min_score,
        args.calibration_count,
        args.x_offset,
    )


if __name__ == "__main__":
    main()
