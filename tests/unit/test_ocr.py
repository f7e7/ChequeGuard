"""Exercise the OCR gate and exact metrics without loading model weights."""

import signal
import subprocess
import unittest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import patch

from chequeguard.ocr import OCRUnavailable, PaddleOCRWorker, probe_paddle_cpu
from chequeguard.ocr.evaluation import transcription_errors
from chequeguard.ocr.runtime import RuntimeProbe


class RuntimeProbeTests(unittest.TestCase):
    @patch("chequeguard.ocr.runtime.subprocess.run")
    @patch("chequeguard.ocr.runtime.version", side_effect=PackageNotFoundError)
    def test_missing_runtime_does_not_run_child(self, metadata, run) -> None:
        self.assertEqual(probe_paddle_cpu().status, "missing")
        run.assert_not_called()

    @patch("chequeguard.ocr.runtime.version", return_value="3.3.0")
    @patch("chequeguard.ocr.runtime.subprocess.run")
    def test_sigill_preserves_signal_and_diagnostic(self, run, metadata) -> None:
        run.return_value = subprocess.CompletedProcess([], -signal.SIGILL, "", "Fatal Python error: Illegal instruction\n")
        result = probe_paddle_cpu()
        self.assertEqual((result.status, result.version, result.returncode), ("sigill", "3.3.0", -signal.SIGILL))
        self.assertIn("Illegal instruction", result.diagnostic)
        self.assertEqual(run.call_args.kwargs["env"]["FLAGS_use_mkldnn"], "0")

    @patch("chequeguard.ocr.runtime.version", return_value="3.3.0")
    @patch("chequeguard.ocr.runtime.subprocess.run", side_effect=subprocess.TimeoutExpired([], 1))
    def test_timeout_remains_unavailable(self, run, metadata) -> None:
        self.assertEqual(probe_paddle_cpu(timeout_seconds=1).status, "timeout")

    @patch("chequeguard.ocr.runtime.version", return_value="3.3.0")
    @patch("chequeguard.ocr.runtime.subprocess.run")
    def test_success_requires_result_marker(self, run, metadata) -> None:
        run.return_value = subprocess.CompletedProcess([], 0, "", "")
        self.assertEqual(probe_paddle_cpu().status, "failed")
        run.return_value.stdout = "chequeguard-paddle-cpu-ok\n"
        self.assertEqual(probe_paddle_cpu().status, "ready")

    @patch("chequeguard.ocr.pipeline.probe_paddle_cpu", return_value=RuntimeProbe("sigill", "3.3.0", -4))
    def test_failed_probe_prevents_any_model_access(self, probe) -> None:
        with patch("chequeguard.ocr.pipeline._model_dir") as model_dir:
            with self.assertRaisesRegex(OCRUnavailable, "sigill"):
                PaddleOCRWorker.from_local_models(Path("unused"))
            model_dir.assert_not_called()


class TranscriptionErrorsTests(unittest.TestCase):
    def test_distinguishes_literal_persian_arabic_and_western_glyphs(self) -> None:
        cer, wer = transcription_errors([("کی ۱۲۳", "كي ١٢3"), ("ریال", "ریال")])
        self.assertEqual((cer.edits, cer.reference_units), (5, 10))
        self.assertEqual((wer.edits, wer.reference_units), (2, 3))

    def test_missing_read_and_undefined_denominator(self) -> None:
        cer, wer = transcription_errors([("ریال", "")])
        self.assertEqual((cer.rate, wer.rate), (1.0, 1.0))
        self.assertEqual(tuple(result.rate for result in transcription_errors([])), (None, None))
