"""Explicit persistence of the original and lossless processed variants."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile

from PIL import Image

from .pipeline import PIPELINE_VERSION, PreprocessingResult


def save_preprocessing(result: PreprocessingResult, destination: Path) -> Path:
    """Publish a new artifact directory and return the metadata path."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Preprocessing destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = {"JPEG": "jpg", "PNG": "png", "TIFF": "tiff"}[result.original.format]
    original_name = f"original.{suffix}"
    metadata = {
        "pipeline_version": PIPELINE_VERSION,
        "original": {
            "path": original_name, "sha256": result.original.sha256, "format": result.original.format,
            "size": result.original.size, "exif_orientation": result.original.exif_orientation,
            "encoded_bytes": len(result.original.data),
        },
        "profile": asdict(result.profile),
        "variants": {name: {"path": f"{name}.png", **asdict(result.quality[name])} for name in result.variants},
        "original_to_processed": result.original_to_processed.tolist(),
        "estimated_skew_degrees": result.estimated_skew_degrees,
        "applied_rotation_degrees": result.applied_rotation_degrees,
        "geometry_flags": result.geometry_flags,
        "timing_ms": asdict(result.timing),
    }
    # Keep the new directory private and stage all files before publishing it.
    with tempfile.TemporaryDirectory(prefix=".preprocess-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir(mode=0o700)
        (stage / original_name).write_bytes(result.original.data)
        for name, pixels in result.variants.items():
            Image.fromarray(pixels).save(stage / f"{name}.png", compress_level=3)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    return destination / "metadata.json"
