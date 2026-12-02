"""Affine geometry and conservative horizontal-line deskew."""

from __future__ import annotations

from math import ceil

import cv2
import numpy as np
from numpy.typing import NDArray

Pixels = NDArray[np.uint8]
Matrix = NDArray[np.float64]


def orientation_matrix(size: tuple[int, int], orientation: int) -> Matrix:
    """Map encoded pixel centers to canonically oriented centers."""
    w, h = size
    rows = (
        ((1, 0, 0), (0, 1, 0)),
        ((-1, 0, w - 1), (0, 1, 0)),
        ((-1, 0, w - 1), (0, -1, h - 1)),
        ((1, 0, 0), (0, -1, h - 1)),
        ((0, 1, 0), (1, 0, 0)),
        ((0, -1, h - 1), (1, 0, 0)),
        ((0, -1, h - 1), (-1, 0, w - 1)),
        ((0, 1, 0), (-1, 0, w - 1)),
    )
    return np.array((*rows[orientation - 1], (0, 0, 1)), dtype=np.float64)


def resize(image: Pixels, max_side: int) -> tuple[Pixels, Matrix]:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image, np.eye(3)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    sx, sy = w / width, h / height
    matrix = np.array(((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)))
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA), matrix


def estimate_skew(gray: Pixels) -> float | None:
    """Return a corrective angle from agreeing lines at separated page heights."""
    preview, _ = resize(gray, 800)
    h, w = preview.shape
    if w < 100 or h < 50:
        return None
    edges = cv2.Canny(preview, 35, 100)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(20, w // 12),
                            minLineLength=max(30, w // 6), maxLineGap=max(4, w // 55))
    if lines is None:
        return None
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    angles = (np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 180 - 90
    horizontal = np.abs(angles) <= 25
    weights = np.hypot((x2 - x1)[horizontal], (y2 - y1)[horizontal])
    angles = angles[horizontal]
    if len(angles) < 2:
        return None
    order = np.argsort(angles)
    median = angles[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]]
    inliers = np.abs(angles - median) <= 1.25
    centers = ((y1 + y2) / 2)[horizontal][inliers]
    if weights[inliers].sum() < 0.65 * weights.sum() or np.ptp(centers) < h * 0.12:
        return None
    return float(np.average(angles[inliers], weights=weights[inliers]))


def paper_color(rgb: Pixels) -> tuple[int, int, int]:
    """Use bright perimeter pixels for synthetic margins, with a white fallback."""
    edge = np.concatenate((rgb[0, ::8], rgb[-1, ::8], rgb[::8, 0], rgb[::8, -1]))
    bright = edge[edge.min(axis=1) >= 180]
    if not len(bright):
        return 255, 255, 255
    red, green, blue = np.median(bright, axis=0).astype(int).tolist()
    return red, green, blue


def rotate(rgb: Pixels, angle: float, background: tuple[int, int, int]) -> tuple[Pixels, Matrix]:
    """Rotate on an expanded canvas to keep source edges available."""
    h, w = rgb.shape[:2]
    affine = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    corners = np.array(((-0.5, -0.5), (w - 0.5, -0.5), (-0.5, h - 0.5), (w - 0.5, h - 0.5)))
    bounds = corners @ affine[:, :2].T + affine[:, 2]
    out_w, out_h = (ceil(float(span)) for span in np.ptp(bounds, axis=0))
    affine[:, 2] += -0.5 - bounds.min(axis=0)
    rotated = cv2.warpAffine(rgb, affine, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=background)
    return rotated, np.vstack((affine, (0, 0, 1)))
