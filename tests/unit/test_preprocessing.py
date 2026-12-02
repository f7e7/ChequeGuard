"""Model-free image validation and geometric/photometric regression tests."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from chequeguard.preprocessing import (
    ImageLimits, ImageValidationError, PreprocessingProfile, preprocess_document, save_preprocessing,
)


def encoded(image: Image.Image, fmt: str = "PNG", **options: object) -> bytes:
    buffer = BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def document(size: tuple[int, int] = (720, 340), paper: int = 246, ink: int = 35) -> Image.Image:
    image = Image.new("RGB", size, (paper,) * 3)
    dark = (ink,) * 3
    draw = ImageDraw.Draw(image)
    w, h = size
    draw.rectangle((w // 12, h // 10, w * 11 // 12, h * 9 // 10), outline=dark, width=4)
    for position in (2, 4, 6):
        y = h * position // 9
        draw.line((w // 7, y, w * 6 // 7, y), fill=dark, width=max(3, h // 40))
        draw.text((w // 4, y + 10), "SYNTHETIC  |  100,000  |  1404/03/07", fill=dark)
    return image


class PreprocessingTests(unittest.TestCase):
    def test_clean_profiles_keep_color_and_optional_variants(self) -> None:
        source = document()
        data = encoded(source)
        minimal = preprocess_document(data, "minimal")
        balanced = preprocess_document(data)
        threshold = preprocess_document(data, "threshold")

        self.assertEqual(minimal.original.data, data)
        np.testing.assert_array_equal(minimal.variants["color"], np.asarray(source))
        self.assertEqual(set(minimal.variants), {"color"})
        self.assertEqual(set(balanced.variants), {"color", "grayscale", "enhanced"})
        self.assertEqual(set(threshold.variants), {*balanced.variants, "thresholded"})
        self.assertEqual(set(np.unique(threshold.variants["thresholded"])), {0, 255})
        self.assertEqual(balanced.applied_rotation_degrees, 0)
        self.assertNotIn("nearly_uniform", minimal.quality["color"].flags)
        self.assertGreater(balanced.timing.total_ms, 0)

    def test_low_contrast_is_flagged_and_enhanced_independently(self) -> None:
        result = preprocess_document(encoded(document(paper=170, ink=153)),
                                     PreprocessingProfile(deskew=False, padding=0, denoise=False))
        self.assertIn("low_contrast", result.quality["grayscale"].flags)
        self.assertGreater(result.quality["enhanced"].contrast_span, result.quality["grayscale"].contrast_span)
        self.assertFalse(result.variants["grayscale"].flags.writeable)

    def test_median_reduces_impulse_noise(self) -> None:
        reference = np.asarray(document().convert("L"))
        damaged = reference.copy()
        rng = np.random.default_rng(42)
        mask = rng.random(reference.shape) < 0.06
        damaged[mask] = rng.choice([0, 255], size=mask.sum())
        result = preprocess_document(encoded(Image.fromarray(damaged)),
                                     PreprocessingProfile(deskew=False, padding=0, enhance_contrast=False))
        raw_error = np.abs(result.variants["grayscale"].astype(int) - reference).mean()
        filtered_error = np.abs(result.variants["enhanced"].astype(int) - reference).mean()
        self.assertLess(filtered_error, raw_error / 3)

    def test_deskew_in_both_directions_preserves_corners(self) -> None:
        for angle in (-4.0, 5.0):
            with self.subTest(angle=angle):
                tilted = document().rotate(angle, Image.Resampling.BICUBIC, fillcolor="white", expand=True)
                result = preprocess_document(encoded(tilted), PreprocessingProfile(padding=0))
                self.assertAlmostEqual(result.applied_rotation_degrees, -angle, delta=0.8)
                # Encoded rightward lines tilted by Pillow should become horizontal.
                theta = np.deg2rad(angle)
                line = np.array([np.cos(theta), -np.sin(theta)])
                corrected = result.original_to_processed[:2, :2] @ line
                self.assertLess(abs(corrected[1] / corrected[0]), 0.015)
                corners = np.array([[x, y, 1] for x in (-0.5, tilted.width - 0.5)
                                    for y in (-0.5, tilted.height - 0.5)])
                mapped = (corners @ result.original_to_processed.T)[:, :2]
                w, h = result.quality["color"].size
                self.assertTrue((mapped >= -0.50001).all())
                self.assertTrue((mapped <= np.array([w, h]) - 0.49999).all())
                np.testing.assert_allclose(result.to_original(mapped), corners[:, :2], atol=1e-8)

    def test_deskew_respects_bound_and_abstains_for_blank_image(self) -> None:
        tilted = document().rotate(6, Image.Resampling.BICUBIC, fillcolor="white")
        strict = preprocess_document(encoded(tilted), PreprocessingProfile(max_skew_degrees=2))
        self.assertIn("skew_outside_limit", strict.geometry_flags)
        self.assertEqual(strict.applied_rotation_degrees, 0)
        blank = preprocess_document(encoded(Image.new("RGB", (240, 150), "white")), "threshold")
        self.assertIn("skew_unresolved", blank.geometry_flags)
        self.assertIn("nearly_uniform", blank.quality["thresholded"].flags)

    def test_aspect_ratio_padding_and_pixels_with_different_resolutions(self) -> None:
        for size in ((160, 90), (2000, 1000), (600, 1200)):
            with self.subTest(size=size):
                profile = PreprocessingProfile(max_side=720, deskew=False, padding=10)
                result = preprocess_document(encoded(document(size)), profile)
                w, h = result.quality["color"].size
                self.assertLessEqual(max(w, h), profile.max_side)
                self.assertLessEqual(max(w - 20, h - 20), max(size))
                self.assertAlmostEqual((w - 20) / (h - 20), size[0] / size[1], delta=0.01)
                x, y = result.to_original((9.5, 9.5))
                self.assertAlmostEqual(x, -0.5)
                self.assertAlmostEqual(y, -0.5)

    def test_transparency_is_composited_without_replacing_source(self) -> None:
        source = Image.new("RGBA", (90, 60), (0, 0, 255, 0))
        source.putpixel((20, 20), (0, 0, 255, 255))
        data = encoded(source)
        result = preprocess_document(data, "minimal")
        np.testing.assert_array_equal(result.variants["color"][0, 0], [255, 255, 255])
        np.testing.assert_array_equal(result.variants["color"][20, 20], [0, 0, 255])
        self.assertEqual(result.original.data, data)

    def test_all_exif_transforms_map_actual_encoded_pixels(self) -> None:
        source = Image.new("RGB", (80, 48), "white")
        source.putpixel((10, 15), (10, 20, 30))
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[274] = orientation
                result = preprocess_document(encoded(source, exif=exif), "minimal")
                self.assertEqual(result.original.exif_orientation, orientation)
                y, x = np.argwhere(result.variants["color"][:, :, 0] == 10)[0]
                np.testing.assert_array_equal(result.to_original((x, y)), (10, 15))

    def test_jpeg_and_single_page_tiff_orientation(self) -> None:
        for fmt, options in (("JPEG", {"quality": 95}), ("TIFF", {"compression": "raw"}),
                             ("TIFF", {"compression": "tiff_lzw"})):
            with self.subTest(fmt=fmt, options=options):
                exif = Image.Exif()
                exif[274] = 6
                source = Image.new("RGB", (100, 60), "white")
                ImageDraw.Draw(source).rectangle((0, 0, 15, 15), fill="red")
                result = preprocess_document(encoded(source, fmt, exif=exif, **options), "minimal")
                self.assertEqual(result.original.size, (100, 60))
                self.assertEqual(result.quality["color"].size, (60, 100))
                self.assertGreater(result.variants["color"][7, 52, 0], 200)
                self.assertLess(result.variants["color"][7, 52, 1], 40)
                self.assertEqual(result.original.format, fmt)
                np.testing.assert_array_equal(result.to_original((52, 7)), (7, 7))

    def test_invalid_type_size_corruption_and_multiple_frames(self) -> None:
        source = document()
        png = encoded(source)
        jpeg = encoded(source, "JPEG")
        damaged_png = bytearray(png)
        damaged_png[png.index(b"IDAT") + 16] ^= 0x55
        cases = (
            (b"", ImageLimits()),
            (b"<html>not an image</html>", ImageLimits()),
            (encoded(source, "GIF"), ImageLimits()),
            (png, ImageLimits(max_bytes=len(png) - 1)),
            (png, ImageLimits(max_pixels=5000)),
            (png, ImageLimits(max_side=640)),
            (encoded(Image.new("RGB", (50, 20))), ImageLimits()),
            (bytes(damaged_png), ImageLimits()),
            (jpeg[:len(jpeg) // 2], ImageLimits()),
            (encoded(source, "TIFF"), ImageLimits(allow_tiff=False)),
            (encoded(source, "TIFF", save_all=True, append_images=[source]), ImageLimits()),
            (encoded(source, save_all=True, append_images=[Image.new("RGB", source.size, "black")]), ImageLimits()),
        )
        for index, (data, limits) in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ImageValidationError):
                preprocess_document(data, limits=limits)

    def test_path_validation_and_persists_original_and_lossless_outputs(self) -> None:
        data = encoded(document(), "JPEG")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = root / "mislabeled.png"
            invalid.write_bytes(data)
            with self.assertRaisesRegex(ImageValidationError, "format"):
                preprocess_document(invalid)
            rejected = root / "mislabeled.gif"
            rejected.write_bytes(data)
            with self.assertRaisesRegex(ImageValidationError, "extension"):
                preprocess_document(rejected)

            source = root / "sample.JPG"
            source.write_bytes(data)
            profile = replace(PreprocessingProfile(), adaptive_threshold=True, deskew=False)
            result = preprocess_document(source, profile)
            metadata_path = save_preprocessing(result, root / "output")
            metadata = json.loads(metadata_path.read_text())
            self.assertEqual(metadata["original"]["sha256"], result.original.sha256)
            np.testing.assert_array_equal(metadata["original_to_processed"], result.original_to_processed)
            self.assertEqual(source.read_bytes(), data)
            self.assertEqual((metadata_path.parent / metadata["original"]["path"]).read_bytes(), data)
            for name, variant in metadata["variants"].items():
                with Image.open(metadata_path.parent / variant["path"]) as saved:
                    np.testing.assert_array_equal(np.asarray(saved), result.variants[name])
                    self.assertFalse(saved.getexif())
            with self.assertRaises(FileExistsError):
                save_preprocessing(result, metadata_path.parent)
