"""CPU document OCR using the selected, separately installed Paddle models."""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np

from chequeguard.preprocessing import PreprocessingResult
from chequeguard.preprocessing.geometry import Pixels

from .runtime import OCRUnavailable, probe_paddle_cpu

DETECTOR = "PP-OCRv5_mobile_det"
RECOGNIZER = "arabic_PP-OCRv5_mobile_rec"
_FILES = ("inference.json", "inference.yml", "inference.pdiparams")
_WRAPPERS = {"paddleocr": "3.3.2", "paddlex": "3.3.11"}
Polygon = tuple[tuple[float, float], ...]


class _Result(Protocol):
    @property
    def json(self) -> Mapping[str, object]: ...

    def __getitem__(self, key: str) -> object: ...


class _Predictor(Protocol):
    def predict(self, image: Pixels, *, batch_size: int) -> Sequence[_Result]: ...

    def close(self) -> None: ...


def _bounds(polygon: Polygon) -> tuple[float, float, float, float]:
    if len(polygon) != 4 or any(len(point) != 2 or not all(map(math.isfinite, point)) for point in polygon):
        raise ValueError("Expected four finite OCR points")
    x, y = zip(*polygon)
    if min(x) == max(x) or min(y) == max(y):
        raise ValueError("Empty OCR bounds")
    return min(x), min(y), max(x), max(y)


@dataclass(frozen=True)
class OCRRegion:
    index: int
    text: str
    confidence: float
    processed_polygon: Polygon
    original_polygon: Polygon
    recognition_ms: float
    raw_json: str

    @property
    def original_bbox(self) -> tuple[float, float, float, float]:
        """Return the enclosing rectangle in encoded image coordinates (x0, y0, x1, y1)."""
        return _bounds(self.original_polygon)

    @property
    def processed_bbox(self) -> tuple[float, float, float, float]:
        """Layout coordinates after orientation and deskew."""
        return _bounds(self.processed_polygon)


@dataclass(frozen=True)
class OCRDocument:
    image_sha256: str
    profile: str
    variant: str
    detector: str
    recognizer: str
    regions: tuple[OCRRegion, ...]
    raw_detection_json: str
    detection_ms: float
    total_ms: float
    process_peak_rss_kib: int


def _polygon(points: np.ndarray) -> Polygon:
    return tuple((float(x), float(y)) for x, y in points)


def _single(results: Sequence[_Result]) -> _Result:
    if len(results) != 1:
        raise ValueError(f"Expected exactly one Paddle result, received {len(results)}")
    return results[0]


def _model_dir(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    missing = [file for file in _FILES if not (path / file).is_file() or not (path / file).stat().st_size]
    if missing:
        raise OCRUnavailable(f"Incomplete local model {name}: {', '.join(missing)}")
    return path


class PaddleOCRWorker:
    """Own one detector and one recognizer in a serial, isolated Linux worker."""

    def __init__(
        self, detector: _Predictor, recognizer: _Predictor,
        crop: Callable[[Pixels, Sequence[np.ndarray]], Sequence[Pixels]],
    ) -> None:
        self._detector, self._recognizer, self._crop = detector, recognizer, crop
        self._closed = False

    @classmethod
    def from_local_models(cls, root: Path, *, cpu_threads: int = 2) -> "PaddleOCRWorker":
        """Load only explicitly cached checkpoints after the model-free gate passes."""
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        probe = probe_paddle_cpu()
        if probe.status != "ready":
            detail = probe.diagnostic.splitlines()[0] if probe.diagnostic else ""
            raise OCRUnavailable(f"Paddle CPU probe: {probe.status} ({probe.returncode}). {detail}")
        for name, expected in _WRAPPERS.items():
            try:
                installed = version(name)
            except PackageNotFoundError:
                installed = "missing"
            if installed != expected:
                raise OCRUnavailable(f"Expected {name}=={expected}, found {installed}")
        detection_dir, recognition_dir = (_model_dir(root, name) for name in (DETECTOR, RECOGNIZER))
        from paddleocr import TextDetection, TextRecognition
        from paddlex.inference.pipelines.components import CropByPolys

        options = dict(device="cpu", cpu_threads=cpu_threads, enable_mkldnn=False, enable_hpi=False)
        crop = CropByPolys(det_box_type="quad")
        detector = TextDetection(model_name=DETECTOR, model_dir=str(detection_dir), **options)
        try:
            recognizer = TextRecognition(model_name=RECOGNIZER, model_dir=str(recognition_dir), **options)
        except Exception:
            detector.close()
            raise
        return cls(detector, recognizer, crop)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._recognizer.close()
            finally:
                self._detector.close()

    def recognize(self, document: PreprocessingResult, *, variant: str = "color") -> OCRDocument:
        if self._closed:
            raise RuntimeError("OCR worker is closed")
        if variant not in document.variants:
            raise ValueError(f"Unknown preprocessing variant: {variant}")
        started = perf_counter()
        image = document.variants[variant]
        conversion = cv2.COLOR_GRAY2BGR if image.ndim == 2 else cv2.COLOR_RGB2BGR
        bgr = cv2.cvtColor(image, conversion)
        tick = perf_counter()
        detection = _single(self._detector.predict(bgr, batch_size=1))
        detection_ms = (perf_counter() - tick) * 1000
        polygons = [np.asarray(p) for p in detection["dt_polys"]]
        if any(p.shape != (4, 2) or not np.isfinite(p).all() for p in polygons):
            raise ValueError("Expected finite detector quadrilaterals")
        raw_detection = json.dumps(detection.json, ensure_ascii=False, allow_nan=False)
        regions = []
        crops = list(self._crop(bgr, [p.copy() for p in polygons])) if polygons else []
        for index, (polygon, crop) in enumerate(zip(polygons, crops, strict=True)):
            tick = perf_counter()
            result = _single(self._recognizer.predict(crop, batch_size=1))
            recognition_ms = (perf_counter() - tick) * 1000
            text, score = result["rec_text"], float(result["rec_score"])
            if not isinstance(text, str) or not 0 <= score <= 1:
                raise ValueError(f"Invalid Paddle recognition result for region {index}")
            regions.append(OCRRegion(
                index, text, score, _polygon(polygon), _polygon(document.to_original(polygon)),
                recognition_ms, json.dumps(result.json, ensure_ascii=False, allow_nan=False),
            ))
        return OCRDocument(
            document.original.sha256, document.profile.name, variant, DETECTOR, RECOGNIZER,
            tuple(regions), raw_detection, detection_ms, (perf_counter() - started) * 1000,
            getrusage(RUSAGE_SELF).ru_maxrss,
        )
