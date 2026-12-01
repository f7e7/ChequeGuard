"""Tests for diagnostic failure handling; no ML imports or model loading."""

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "check_environment", Path(__file__).resolve().parents[1] / "scripts" / "check_environment.py"
)
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


class EnvironmentChecksTest(unittest.TestCase):
    def test_illegal_instruction_is_not_success(self):
        result = subprocess.CompletedProcess([], -signal.SIGILL, "", "")
        with patch.object(checks.subprocess, "run", return_value=result):
            record = checks.run_check("paddle", 5)
        self.assertFalse(record["passed"])
        self.assertEqual(record["error"], "illegal_instruction")

    def test_success_requires_result_marker(self):
        result = subprocess.CompletedProcess([], 0, "unrelated output", "")
        with patch.object(checks.subprocess, "run", return_value=result):
            self.assertFalse(checks.run_check("numpy", 5)["passed"])

    def test_result_can_follow_library_messages(self):
        result = subprocess.CompletedProcess([], 0, "library notice\nCHECK_RESULT=" + json.dumps({"ok": True}), "")
        with patch.object(checks.subprocess, "run", return_value=result):
            record = checks.run_check("numpy", 5)
        self.assertTrue(record["passed"])
        self.assertEqual(record["details"], {"ok": True})

    def test_timeout_is_reported(self):
        with patch.object(checks.subprocess, "run", side_effect=subprocess.TimeoutExpired([], 5)):
            record = checks.run_check("torch", 5)
        self.assertFalse(record["passed"])
        self.assertEqual(record["error"], "timeout")

    def test_diagnostics_force_offline_and_consistent_threads(self):
        with patch.dict(os.environ, {"CPU_THREADS": "2", "HF_HUB_OFFLINE": "0", "OMP_NUM_THREADS": "99"}):
            checks.configure_environment()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")

    def test_invalid_thread_limit_is_rejected(self):
        for value in ("0", "-1", "65", "not-a-number"):
            with self.subTest(value=value), patch.dict(os.environ, {"CPU_THREADS": value}):
                with self.assertRaises(ValueError):
                    checks.configure_environment()


if __name__ == "__main__":
    unittest.main()
