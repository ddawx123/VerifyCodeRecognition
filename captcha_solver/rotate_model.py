"""CNN support for selecting the upright member of Hough rotation candidates."""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from captcha_solver.vision import RotationEstimate, _as_bgr, estimate_rotation_candidates


ROTATE_IMAGE_SIZE = 96
ROTATE_CLASS_COUNT = 4
MAX_SLIDER_CORRECTION_DEG = 300.0
DEFAULT_ROTATE_MODEL = "models/rotate/rotation_classifier.keras"


@dataclass
class RotationPrediction:
    correction_deg: float
    confidence: float
    hough_confidence: float
    candidate_scores: List[float]


def circular_distance_deg(left: float, right: float) -> float:
    difference = (float(left) - float(right)) % 360.0
    return min(difference, 360.0 - difference)


def candidate_orientation_classes(
    candidates: Sequence[float], correction_deg: float, tolerance_deg: float = 5.0
) -> Tuple[int, List[int], float]:
    """Map candidate angles to upright/CW90/180/CCW90 classes.

    The candidate nearest the labeled correction is class zero. The other
    candidates are 90-degree turns relative to that upright view.
    """
    if len(candidates) != ROTATE_CLASS_COUNT:
        raise ValueError("Expected four 90-degree-symmetric correction candidates")
    distances = [circular_distance_deg(value, correction_deg) for value in candidates]
    correct_index = int(np.argmin(distances))
    best_error = float(distances[correct_index])
    if best_error > tolerance_deg:
        raise ValueError(
            "Hough candidates miss the labeled correction by {:.1f} degrees".format(best_error)
        )

    classes = []
    for candidate in candidates:
        delta = (float(candidate) - float(correction_deg) + 180.0) % 360.0 - 180.0
        quarter_turn = int(round(delta / 90.0))
        residual = abs(delta - 90.0 * quarter_turn)
        if residual > tolerance_deg:
            raise ValueError("Hough candidates are not separated by 90-degree turns")
        classes.append(quarter_turn % ROTATE_CLASS_COUNT)
    return correct_index, classes, best_error


def _rotate_for_css_correction(image: np.ndarray, correction_deg: float) -> np.ndarray:
    """Apply a page CSS rotate(correction) to the square source image."""
    bgr = _as_bgr(image)
    height, width = bgr.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    # OpenCV's positive angle is visually opposite CSS rotate() in y-down image coordinates.
    matrix = cv2.getRotationMatrix2D(center, -float(correction_deg), 1.0)
    return cv2.warpAffine(
        bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def prepare_candidate_views(
    image: np.ndarray,
    candidates: Sequence[float],
    image_size: int = ROTATE_IMAGE_SIZE,
) -> np.ndarray:
    """Create the four images the page would show after each candidate turn."""
    views = []
    for candidate in candidates:
        corrected = _rotate_for_css_correction(image, candidate)
        resized = cv2.resize(corrected, (image_size, image_size), interpolation=cv2.INTER_AREA)
        views.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    return np.asarray(views, dtype=np.uint8)


def build_rotation_classifier(input_shape=(ROTATE_IMAGE_SIZE, ROTATE_IMAGE_SIZE, 3)):
    """Build a small four-class CNN for candidate-view orientation."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="candidate_image")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    for filters in (16, 32, 64):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.Conv2D(96, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(ROTATE_CLASS_COUNT, activation="softmax", name="orientation")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="rotate_candidate_classifier")
    legacy_optimizers = getattr(tf.keras.optimizers, "legacy", None)
    optimizer = (
        legacy_optimizers.Adam(learning_rate=1e-3)
        if legacy_optimizers is not None
        else tf.keras.optimizers.Adam(learning_rate=1e-3)
    )
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class RotateRecognizer:
    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, model_path: str):
        import tensorflow as tf

        return cls(tf.keras.models.load_model(model_path))

    def predict(
        self,
        image: np.ndarray,
        estimate: RotationEstimate = None,
    ) -> RotationPrediction:
        estimate = estimate or estimate_rotation_candidates(image)
        candidates = estimate.all_correction_candidates_deg
        views = prepare_candidate_views(image, candidates)
        probabilities = self.model.predict(views, verbose=0)
        upright_scores = np.asarray(probabilities, dtype=np.float32)[:, 0]
        valid_indices = [
            index
            for index, value in enumerate(candidates)
            if float(value) <= MAX_SLIDER_CORRECTION_DEG
        ]
        if not valid_indices:
            raise ValueError("No Hough candidate is within the slider's 0–300 degree range")
        ranked = sorted(valid_indices, key=lambda index: float(upright_scores[index]), reverse=True)
        best_index = ranked[0]
        second_score = float(upright_scores[ranked[1]]) if len(ranked) > 1 else 0.0
        confidence = max(0.0, float(upright_scores[best_index]) - second_score)
        return RotationPrediction(
            correction_deg=float(candidates[best_index]),
            confidence=confidence,
            hough_confidence=float(estimate.confidence),
            candidate_scores=[float(value) for value in upright_scores],
        )
