"""OpenCV baselines for the image-based CAPTCHA challenges.

The slide task matches Canny edges of the piece alpha silhouette against the background.
The rotate task measures the square image border. A square border only gives an
orientation modulo 90 degrees, so the returned correction values are candidates,
not a uniquely determined answer.
"""

import base64
import math
import re
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


SLIDE_X_OFFSET = -2
SLIDE_CONFIDENCE_THRESHOLD = 0.45


@dataclass
class SlideEstimate:
    x: int
    y: int
    score: float
    alternate_score: float
    confidence: float


@dataclass
class RotationEstimate:
    border_orientation_deg: float
    correction_candidates_deg: List[float]
    all_correction_candidates_deg: List[float]
    confidence: float


def decode_image_data(uri: str) -> np.ndarray:
    """Decode a data:image URI to an OpenCV image array."""
    if not isinstance(uri, str):
        raise ValueError("Expected an image data URI string")
    match = re.match(r"^data:image/[^;,]+;base64,(.*)$", uri, re.DOTALL)
    if not match:
        raise ValueError("Expected a base64 encoded data:image URI")
    try:
        encoded = base64.b64decode(match.group(1), validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Image data URI contains invalid base64") from exc
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("OpenCV could not decode the image data URI")
    return image


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] == 3:
        return image
    raise ValueError("Expected a grayscale, BGR, or BGRA image")


def locate_slide_piece(
    background: np.ndarray,
    piece: np.ndarray,
    piece_top: Optional[int] = None,
    y_tolerance: int = 2,
    x_offset: int = SLIDE_X_OFFSET,
) -> SlideEstimate:
    """Locate a transparent jigsaw piece by matching its silhouette edges.

    ``piece_top`` is expressed in the background image's natural pixel
    coordinates. Restricting the search to the piece's known horizontal band
    prevents unrelated scene details from becoming the best match. Edge
    matching is used because the missing slot is often darkened, so its color
    pixels do not match the original piece pixels. ``x_offset`` corrects a
    systematic coordinate bias measured from labeled local samples.
    """
    background = _as_bgr(background)
    if piece.ndim == 2:
        mask = np.full(piece.shape, 255, dtype=np.uint8)
    elif piece.ndim == 3 and piece.shape[2] == 4:
        alpha = piece[:, :, 3]
        mask = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    elif piece.ndim == 3 and piece.shape[2] == 3:
        mask = np.full(piece.shape[:2], 255, dtype=np.uint8)
    else:
        raise ValueError("Expected the puzzle piece to be RGB or RGBA")

    bg_h, bg_w = background.shape[:2]
    piece_h, piece_w = piece.shape[:2]
    if piece_h > bg_h or piece_w > bg_w:
        raise ValueError("Puzzle piece is larger than the background")

    # Ignore the antialiased fringe before extracting a stable binary outline.
    mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    if not np.any(mask):
        raise ValueError("Puzzle piece has no usable opaque pixels")
    template_edges = cv2.Canny(mask, 50, 150)
    background_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    background_edges = cv2.Canny(background_gray, 40, 120)
    if not np.any(template_edges):
        raise ValueError("Could not extract the puzzle piece silhouette")
    scores = cv2.matchTemplate(
        background_edges, template_edges, cv2.TM_CCORR_NORMED
    )
    if piece_top is not None:
        max_y = scores.shape[0] - 1
        tolerance = max(0, int(y_tolerance))
        y_start = max(0, int(piece_top) - tolerance)
        y_end = min(max_y, int(piece_top) + tolerance)
        if y_start > y_end:
            raise ValueError("piece_top is outside the valid background search area")
        restricted = np.full_like(scores, -1.0)
        restricted[y_start:y_end + 1, :] = scores[y_start:y_end + 1, :]
        scores = restricted
    _, best_score, _, best_point = cv2.minMaxLoc(scores)
    if best_score < 0:
        raise ValueError("No valid slide match position was found")

    # Suppress the same match and its immediately adjacent positions before
    # measuring the next-best peak; this gives a useful ambiguity margin.
    alternate = scores.copy()
    x, y = best_point
    x0 = max(0, x - piece_w // 2)
    y0 = max(0, y - piece_h // 2)
    x1 = min(alternate.shape[1], x + piece_w // 2 + 1)
    y1 = min(alternate.shape[0], y + piece_h // 2 + 1)
    alternate[y0:y1, x0:x1] = -1.0
    alternate_score = max(0.0, float(cv2.minMaxLoc(alternate)[1]))

    margin = max(0.0, float(best_score) - alternate_score)
    confidence = 0.55 * float(best_score) + 0.45 * min(1.0, margin / 0.10)
    adjusted_x = max(0, min(bg_w - piece_w, int(x) + int(x_offset)))
    return SlideEstimate(
        x=adjusted_x,
        y=int(y),
        score=float(best_score),
        alternate_score=alternate_score,
        confidence=max(0.0, min(1.0, confidence)),
    )


def estimate_rotation_candidates(
    image: np.ndarray, max_correction_deg: float = 300.0
) -> RotationEstimate:
    """Estimate rotation candidates from the white border around a rotated image.

    The outline of a square repeats every 90 degrees. That geometry cannot tell
    which of four orientations is upright; candidate selection needs scene
    semantics, labels, or calibration against the local verifier.
    """
    bgr = _as_bgr(image)
    height, width = bgr.shape[:2]
    if width < 40 or height < 40:
        raise ValueError("Rotation challenge image is too small for border analysis")

    # In the observed challenge the transformed photo is surrounded by a nearly
    # white canvas. Extract that boundary before Hough analysis so tree branches
    # and other scene edges have little influence on the square angle.
    foreground = (np.min(bgr, axis=2) < 245).astype(np.uint8) * 255
    edges = cv2.Canny(foreground, 30, 100)
    min_line = max(20, int(min(width, height) * 0.25))
    threshold = max(12, int(min(width, height) * 0.08))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=threshold,
        minLineLength=min_line,
        maxLineGap=max(6, int(min(width, height) * 0.04)),
    )
    if lines is None:
        raise ValueError("Could not detect the rotated image border")

    # Square sides are perpendicular. Fold their directions into a 90-degree
    # interval using a four-times circular mean.
    vector_x = 0.0
    vector_y = 0.0
    total_length = 0.0
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = [int(value) for value in line]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length <= 0:
            continue
        angle = math.degrees(math.atan2(dy, dx)) % 180.0
        radians = math.radians(angle * 4.0)
        vector_x += length * math.cos(radians)
        vector_y += length * math.sin(radians)
        total_length += length

    if total_length <= 0:
        raise ValueError("Could not measure the rotated image border")

    orientation = (math.degrees(math.atan2(vector_y, vector_x)) / 4.0) % 90.0
    concentration = math.hypot(vector_x, vector_y) / total_length
    coverage = min(1.0, total_length / (2.0 * min(width, height)))
    confidence = max(0.0, min(1.0, concentration * coverage))

    all_candidates = sorted(
        {round((-(orientation + 90.0 * index)) % 360.0, 1) for index in range(4)}
    )
    valid_candidates = [
        value for value in all_candidates if value <= max_correction_deg
    ]
    return RotationEstimate(
        border_orientation_deg=round(orientation, 1),
        correction_candidates_deg=valid_candidates,
        all_correction_candidates_deg=all_candidates,
        confidence=confidence,
    )
