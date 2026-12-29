"""Generate bounded document image variants and retain their spatial provenance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

import cv2
import numpy as np
from numpy.typing import ArrayLike
from PIL import Image

from .geometry import Matrix, Pixels, estimate_skew, orientation_matrix, paper_color, resize, rotate
from .intake import ImageLimits, OriginalImage, load_image

PIPELINE_VERSION = 1


@dataclass(frozen=True)
class PreprocessingProfile:
    name: str = "balanced"
    max_side: int = 1600
    deskew: bool = True
    max_skew_degrees: float = 8.0
    padding: int = 8
    grayscale: bool = True
    denoise: bool = True
    enhance_contrast: bool = True
    adaptive_threshold: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not 64 <= self.max_side <= 2400:
            raise ValueError("A profile needs a name and a long-side limit between 64 and 2400")
        if not 0 <= self.padding <= min(64, (self.max_side - 64) // 2):
            raise ValueError("Padding must leave at least 64 pixels within the long-side limit")
        if not isfinite(self.max_skew_degrees) or not 0.35 <= self.max_skew_degrees <= 12:
            raise ValueError("Deskew limit must be between 0.35 and 12 degrees")


_PROFILES = {
    "minimal": PreprocessingProfile("minimal", deskew=False, padding=0, grayscale=False,
                                    denoise=False, enhance_contrast=False),
    "balanced": PreprocessingProfile(),
    "threshold": PreprocessingProfile("threshold", adaptive_threshold=True),
}


@dataclass(frozen=True)
class ImageQuality:
    size: tuple[int, int]
    contrast_span: float
    laplacian_variance: float
    flags: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessingTiming:
    decode_ms: float
    process_ms: float
    total_ms: float


@dataclass(frozen=True)
class PreprocessingResult:
    original: OriginalImage
    profile: PreprocessingProfile
    variants: Mapping[str, Pixels]
    quality: Mapping[str, ImageQuality]
    original_to_processed: Matrix
    estimated_skew_degrees: float | None
    applied_rotation_degrees: float
    geometry_flags: tuple[str, ...]
    timing: PreprocessingTiming

    def to_original(self, points: ArrayLike) -> Matrix:
        """Map processed (x, y) points back to encoded pixel centers."""
        coordinates = np.asarray(points, dtype=np.float64)
        if coordinates.ndim == 0 or coordinates.shape[-1] != 2:
            raise ValueError("Coordinates must have shape (..., 2)")
        inverse = np.linalg.inv(self.original_to_processed)
        return coordinates @ inverse[:2, :2].T + inverse[:2, 2]


def _quality(gray: Pixels) -> ImageQuality:
    h, w = gray.shape
    preview, _ = resize(gray, 512)
    # A histogram keeps percentile measurement linear in the preview size.
    counts = cv2.calcHist([preview], [0], None, [256], [0, 256]).ravel().cumsum()
    low, high = np.searchsorted(counts, [preview.size * 0.02, preview.size * 0.98])
    span = float(high - low)
    detail = float(cv2.Laplacian(preview, cv2.CV_32F).var())
    flags = []
    if min(h, w) < 128:
        flags.append("low_resolution")
    if span < 30:
        flags.append("low_contrast")
    if detail < 30:
        flags.append("low_edge_detail")
    minimum, maximum, _, _ = cv2.minMaxLoc(preview)
    if maximum - minimum <= 3:
        flags.append("nearly_uniform")
    return ImageQuality((w, h), span, detail, tuple(flags))


def preprocess_document(
    source: bytes | Path, profile: str | PreprocessingProfile = "balanced", *, limits: ImageLimits = ImageLimits(),
) -> PreprocessingResult:
    """Preprocess one document, retaining the exact original bytes and independent variants."""
    return _process(source, profile, limits)[0]


def preprocess_with_original(source: bytes) -> tuple[PreprocessingResult, Image.Image]:
    """Return the upright RGB image for preview without decoding a second time."""
    return _process(source, "balanced", ImageLimits())


def _process(
    source: bytes | Path, profile: str | PreprocessingProfile, limits: ImageLimits,
) -> tuple[PreprocessingResult, Image.Image]:
    if isinstance(profile, str):
        try:
            profile = _PROFILES[profile]
        except KeyError as exc:
            raise ValueError(f"Unknown preprocessing profile: {profile}") from exc
    start = perf_counter()
    original, upright = load_image(source, limits)
    decoded = perf_counter()

    transform = orientation_matrix(original.size, original.exif_orientation)
    limit = profile.max_side - 2 * profile.padding
    rgb, scaling = resize(np.asarray(upright), limit)
    transform = scaling @ transform
    angle = None
    applied = 0.0
    geometry_flags = []
    if profile.deskew:
        angle = estimate_skew(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if angle is None:
            geometry_flags.append("skew_unresolved")
        elif abs(angle) > profile.max_skew_degrees:
            geometry_flags.append("skew_outside_limit")
        elif abs(angle) >= 0.35:
            rgb, rotation = rotate(rgb, angle, paper_color(rgb))
            rgb, scaling = resize(rgb, limit)
            transform = scaling @ rotation @ transform
            applied = angle
    if profile.padding:
        p = profile.padding
        rgb = cv2.copyMakeBorder(rgb, p, p, p, p, cv2.BORDER_CONSTANT, value=paper_color(rgb))
        transform[:2, 2] += p

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    variants = {"color": rgb}
    quality = {"color": _quality(gray)}
    if profile.grayscale:
        variants["grayscale"] = gray
        quality["grayscale"] = quality["color"]
    candidate = gray
    if profile.denoise:
        candidate = cv2.medianBlur(candidate, 3)
    if profile.enhance_contrast:
        candidate = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(candidate)
    if profile.denoise or profile.enhance_contrast:
        variants["enhanced"] = candidate
        quality["enhanced"] = _quality(candidate)
    if profile.adaptive_threshold:
        binary = cv2.adaptiveThreshold(candidate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8)
        variants["thresholded"] = binary
        quality["thresholded"] = _quality(binary)
    for image in variants.values():
        image.setflags(write=False)
    transform.setflags(write=False)
    end = perf_counter()
    timing = PreprocessingTiming((decoded - start) * 1000, (end - decoded) * 1000, (end - start) * 1000)
    return PreprocessingResult(
        original, profile, MappingProxyType(variants), MappingProxyType(quality), transform,
        angle, applied, tuple(geometry_flags), timing,
    ), upright
