"""CLIP score, cache and error handling tests without model weights."""

import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from chequeguard.multimodal.clip_analyzer import ClipAnalyzer, ClipInputError, ClipUnavailable, _unit_vector
from chequeguard.preprocessing import ImageValidationError


def _image(color: str = "white") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 100), color).save(buf, format="PNG")
    return buf.getvalue()


def _vector(a: float, b: float = 0) -> list[float]:
    return [a, b, *([0] * 510)]


class FakeEncoder:
    def __init__(self) -> None:
        self.images = []
        self.texts = []

    def image(self, image):
        self.images.append((image.mode, image.size))
        return _vector(5)

    def text(self, text):
        self.texts.append(text)
        if text == "بسیار بلند":
            raise ClipInputError("Text uses 129 tokens")
        return {"سند": _vector(6, 8), "رسید": _vector(-7), "درخت": _vector(0, 3)}[text], 3


class ClipAnalyzerTests(unittest.TestCase):
    def test_lazy_load_normalized_cosine_order_timing_and_reuse(self) -> None:
        encoder = FakeEncoder()
        with patch("chequeguard.multimodal.clip_analyzer._load_encoder", return_value=encoder) as load:
            analyzer = ClipAnalyzer(cpu_threads=1)
            load.assert_not_called()
            image = _image()
            first = analyzer.score(image, ["  سند  ", "رسید", "درخت", "سند"])
            again = analyzer.score(image, ["سند"])
        load.assert_called_once_with(None, 1)
        self.assertEqual(encoder.images, [("RGB", (320, 100))])
        self.assertEqual(encoder.texts, ["سند", "رسید", "درخت"])
        self.assertEqual([x.candidate_index for x in first.scores], list(range(4)))
        self.assertEqual([x.cosine_similarity for x in first.scores], [0.6, -1.0, 0.0, 0.6])
        self.assertTrue(first.scores[-1].text_cache_hit)
        self.assertFalse(first.image_cache_hit)
        self.assertTrue(again.image_cache_hit)
        self.assertEqual(again.load_ms, 0)
        self.assertGreaterEqual(first.total_ms, first.image_ms + first.load_ms)
        self.assertEqual(first.scores[0].tokens, 3)

    def test_lru_capacity_evicts_and_keys_cache_by_input(self) -> None:
        encoder = FakeEncoder()
        with patch("chequeguard.multimodal.clip_analyzer._load_encoder", return_value=encoder):
            analyzer = ClipAnalyzer(cache_entries=1)
            a, b = _image(), _image("black")
            first = analyzer.score(a, ["سند"])
            self.assertNotEqual(first.image_sha256, analyzer.score(b, ["رسید"]).image_sha256)
            again = analyzer.score(a, ["سند"])
        self.assertFalse(again.image_cache_hit)
        self.assertFalse(again.scores[0].text_cache_hit)
        self.assertEqual(again.scores[0].cosine_similarity, first.scores[0].cosine_similarity)

    def test_unavailable_models_are_reported_offline(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            analyzer = ClipAnalyzer(cache_dir=Path(empty))
            with self.assertRaisesRegex(ClipUnavailable, "Local checkpoint missing"):
                analyzer.score(_image(), ["سند"])

    def test_invalid_images_and_empty_text_rejected_before_loading(self) -> None:
        with patch("chequeguard.multimodal.clip_analyzer._load_encoder") as load:
            analyzer = ClipAnalyzer()
            with self.assertRaises(ImageValidationError):
                analyzer.score(b"invalid file", ["سند"])
            for candidates in ([], ["   "], ["a" * 8193], "سند", ["سند"] * 33):
                with self.subTest(candidates=type(candidates)), self.assertRaises(ClipInputError):
                    analyzer.score(_image(), candidates)
            load.assert_not_called()

    def test_invalid_embeddings_and_token_overflow(self) -> None:
        for vector in ([1.0], _vector(0), _vector(math.nan), _vector(math.inf)):
            with self.subTest(vector=vector[:2]), self.assertRaises(ClipUnavailable):
                _unit_vector(vector)
        with patch("chequeguard.multimodal.clip_analyzer._load_encoder", return_value=FakeEncoder()):
            with self.assertRaisesRegex(ClipInputError, "Candidate 1: Text uses 129 tokens"):
                ClipAnalyzer().score(_image(), ["سند", "بسیار بلند"])
