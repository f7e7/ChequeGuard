"""Test the BLIP worker and decoding policy without loading the checkpoint."""

import io
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from chequeguard.multimodal.blip_captioner import (
    BlipCaptioner, BlipInferenceError, BlipUnavailable, _GeneratedCaption,
    _TorchCaptionBackend, _verify_snapshot, check_blip_availability,
)
from chequeguard.preprocessing import ImageValidationError


def image_bytes(color: str = "ivory") -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (450, 180), color).save(output, format="PNG")
    return output.getvalue()


class BlipCaptionerTests(unittest.TestCase):
    def test_lazy_load_reuse_and_cache_separation_by_length(self) -> None:
        backend = Mock()
        backend.generate.side_effect = [_GeneratedCaption("a document", 3, True), _GeneratedCaption("a", 1, False)]
        with patch("chequeguard.multimodal.blip_captioner._load_backend", return_value=backend) as load:
            worker = BlipCaptioner(cpu_threads=1)
            load.assert_not_called()
            image = image_bytes()
            first = worker.caption(image)
            self.assertEqual(backend.prepare.call_args.args[0].size, (450, 180))
            cached = worker.caption(image)
            short = worker.caption(image, max_new_tokens=1)
        self.assertEqual(first.caption, "a document")
        self.assertFalse(first.cache_hit)
        self.assertFalse(first.hit_token_limit)
        self.assertGreaterEqual(first.total_ms, first.inference_ms)
        self.assertEqual(first.max_new_tokens, 16)
        self.assertTrue(cached.cache_hit)
        self.assertEqual(cached.inference_ms, 0)
        self.assertEqual(cached.image_sha256, short.image_sha256)
        self.assertTrue(short.hit_token_limit)
        self.assertEqual(short.max_new_tokens, 1)
        self.assertEqual(short.generated_tokens, 1)
        self.assertEqual(backend.generate.call_count, 2)
        load.assert_called_once_with(None, 1)

    def test_cache_evicts_least_recent_item(self) -> None:
        backend = Mock()
        backend.generate.return_value = _GeneratedCaption("a document", 3, True)
        with patch("chequeguard.multimodal.blip_captioner._load_backend", return_value=backend):
            worker = BlipCaptioner(cache_entries=1)
            a = image_bytes()
            worker.caption(a)
            worker.caption(image_bytes("gray"))
            self.assertFalse(worker.caption(a).cache_hit)
        self.assertEqual(backend.generate.call_count, 3)

    def test_invalid_images_and_generation_bounds_do_not_load_model(self) -> None:
        with patch("chequeguard.multimodal.blip_captioner._load_backend") as load:
            worker = BlipCaptioner()
            with self.assertRaises(ImageValidationError):
                worker.caption(b"malformed")
            for value in (0, 33, True, 7.5):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    worker.caption(image_bytes(), max_new_tokens=value)
            load.assert_not_called()

    def test_missing_and_corrupt_local_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            path = Path(empty)
            self.assertFalse(check_blip_availability(path).cached)
            with self.assertRaisesRegex(BlipUnavailable, "missing from the local cache"):
                BlipCaptioner(path).caption(image_bytes())
            (path / "pytorch_model.bin").write_bytes(b"not the pinned weights")
            with self.assertRaisesRegex(BlipUnavailable, "integrity checks"):
                _verify_snapshot(path)

    def test_generation_failure_and_blank_output_are_not_cached(self) -> None:
        backend = Mock()
        backend.generate.side_effect = [RuntimeError("failure"), _GeneratedCaption("", 1, True),
                                        _GeneratedCaption("a document", 3, True)]
        with patch("chequeguard.multimodal.blip_captioner._load_backend", return_value=backend):
            worker = BlipCaptioner()
            image = image_bytes()
            with self.assertRaisesRegex(BlipInferenceError, "generation failed"):
                worker.caption(image)
            with self.assertRaisesRegex(BlipInferenceError, "empty caption"):
                worker.caption(image)
            self.assertFalse(worker.caption(image).cache_hit)
        self.assertEqual(backend.generate.call_count, 3)

    def test_model_adapter_uses_one_beam_no_sampling_and_no_text_prompt(self) -> None:
        torch, processor, model, sequence = Mock(), Mock(), Mock(), Mock()
        torch.inference_mode.side_effect = nullcontext
        processor.return_value = {"pixel_values": "rgb tensor"}
        processor.decode.return_value = " a diagram "
        model.generate.return_value = [sequence]
        model.config = SimpleNamespace(text_config=SimpleNamespace(sep_token_id=102))
        sequence.tolist.return_value = [30522, 1037, 11615, 102]
        backend = _TorchCaptionBackend(torch, processor, model)
        image = Image.new("RGB", (450, 180))
        output = backend.generate(backend.prepare(image), 16)
        processor.assert_called_once_with(images=image, return_tensors="pt")
        model.generate.assert_called_once_with(pixel_values="rgb tensor", max_new_tokens=16, num_beams=1,
                                               do_sample=False, use_cache=True)
        self.assertEqual(output, _GeneratedCaption("a diagram", 3, True))
