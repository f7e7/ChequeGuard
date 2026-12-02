"""Optional local OCR. Importing the package does not initialize Paddle."""

from .pipeline import OCRDocument, OCRRegion, PaddleOCRWorker
from .runtime import OCRUnavailable, probe_paddle_cpu

__all__ = ["OCRDocument", "OCRRegion", "OCRUnavailable", "PaddleOCRWorker", "probe_paddle_cpu"]
