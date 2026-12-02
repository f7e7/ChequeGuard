"""Bounded image intake and conversion to upright RGB."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import warnings

from PIL import ExifTags, Image, ImageOps

EXTENSIONS = {".png": "PNG", ".jpeg": "JPEG", ".jpg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}


class ImageValidationError(ValueError):
    """The input cannot be safely decoded as a supported single image."""


@dataclass(frozen=True)
class ImageLimits:
    max_bytes: int = 10 * 1024**2
    max_pixels: int = 20_000_000
    max_side: int = 10_000
    min_side: int = 32
    allow_tiff: bool = True

    def __post_init__(self) -> None:
        if min(self.max_bytes, self.max_pixels, self.min_side) <= 0 or self.max_side < self.min_side:
            raise ValueError("Invalid image limits")


@dataclass(frozen=True)
class OriginalImage:
    data: bytes
    sha256: str
    format: str
    size: tuple[int, int]
    exif_orientation: int


def _read(source: bytes | Path, limit: int) -> tuple[bytes, str | None]:
    if isinstance(source, bytes):
        data, expected = source, None
    elif isinstance(source, Path):
        expected = EXTENSIONS.get(source.suffix.lower())
        if expected is None:
            raise ImageValidationError("Unsupported image file extension")
        try:
            if not source.is_file():
                raise ImageValidationError("Image path must reference a regular file")
            with source.open("rb") as handle:
                data = handle.read(limit + 1)
        except OSError as exc:
            raise ImageValidationError("Cannot read image file") from exc
    else:
        raise TypeError("Image source must be bytes or a pathlib.Path")
    if not data or len(data) > limit:
        raise ImageValidationError("Image file is empty or exceeds the encoded byte limit")
    return data, expected


def _size(image: Image.Image) -> tuple[int, int]:
    if image.format == "TIFF":
        # Pillow can report the oriented dimensions at open time for compressed TIFF.
        return int(image.tag_v2[256]), int(image.tag_v2[257])
    return image.size


def _orientation(image: Image.Image) -> int:
    orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
    return orientation if isinstance(orientation, int) and 1 <= orientation <= 8 else 1


def load_image(source: bytes | Path, limits: ImageLimits = ImageLimits()) -> tuple[OriginalImage, Image.Image]:
    """Decode and orient one file. Original bytes and encoded pixel dimensions survive."""
    data, expected = _read(source, limits.max_bytes)
    formats = ("PNG", "JPEG", "TIFF") if limits.allow_tiff else ("PNG", "JPEG")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=formats) as probe:
                image_format = probe.format
                if image_format not in formats or (expected is not None and image_format != expected):
                    raise ImageValidationError("Decoded image format does not match the allowed file type")
                if getattr(probe, "is_animated", False):
                    raise ImageValidationError("Animated and multipage documents are unsupported")
                size = _size(probe)
                width, height = size
                if (min(size) < limits.min_side or max(size) > limits.max_side
                        or width * height > limits.max_pixels):
                    raise ImageValidationError("Image dimensions exceed the allowed bounds")
                probe.verify()
            with Image.open(BytesIO(data), formats=formats) as image:
                # The pinned Pillow TIFF decoder applies its orientation during load.
                orientation = _orientation(image) if image_format == "TIFF" else 1
                image.load()
                if image_format != "TIFF":
                    orientation = _orientation(image)
                    ImageOps.exif_transpose(image, in_place=True)
                expected_size = size[::-1] if orientation in (5, 6, 7, 8) else size
                if image.size != expected_size:
                    raise ImageValidationError("Decoded image dimensions do not match its orientation")
                if "A" in image.getbands() or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    rgb = Image.new("RGB", image.size, "white")
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    rgb = image.convert("RGB")
    except ImageValidationError:
        raise
    except (OSError, EOFError, SyntaxError, ValueError, TypeError, KeyError, OverflowError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("Unsupported, corrupt, or unsafe image") from exc
    return OriginalImage(data, sha256(data).hexdigest(), image_format, size, orientation), rgb
