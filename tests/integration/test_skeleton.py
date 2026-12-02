import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from tests.support import InfrastructureTestCase


class SkeletonIntegrationTests(InfrastructureTestCase):
    def environment(self) -> dict[str, str]:
        env = os.environ.copy()
        # Override every persistence setting inherited from the real container.
        for name in ("MODEL_CACHE_ROOT", "CACHE_ROOT", "DB_ROOT", "SQLITE_PATH", "OUTPUT_ROOT", "LOG_ROOT"):
            env.pop(name, None)
        env.update({"APP_DATA_ROOT": str(self.root / "runtime"),
                    "DATASET_ROOT": str(self.settings.paths.datasets), "CPU_THREADS": "2", "LOG_LEVEL": "INFO"})
        return env

    def test_imports_do_not_load_ml_or_initialize_storage(self) -> None:
        code = """
import sys
from pathlib import Path
import chequeguard.__main__
import chequeguard.ui.app
from chequeguard.config import Settings
settings = Settings.from_env()
assert not {'torch', 'transformers', 'paddle', 'paddleocr', 'sentence_transformers'} & set(sys.modules)
assert not settings.paths.database.exists()
assert not settings.paths.logs.exists()
"""
        result = subprocess.run([sys.executable, "-c", code], env=self.environment(),
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_process_initializes_and_reports_skeleton_readiness(self) -> None:
        env = self.environment()
        for command in ("init-db", "status"):
            result = subprocess.run([sys.executable, "-m", "chequeguard", command], env=env,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            status = json.loads(result.stdout)
            self.assertTrue(status["ready"])
            self.assertTrue(status["analysis_available"])
            self.assertFalse(status["ocr_available"])
        self.assertTrue(self.settings.paths.database.exists())

    def test_invalid_startup_fails_before_creating_database(self) -> None:
        env = self.environment()
        env["DATASET_ROOT"] = str(self.root / "missing")
        result = subprocess.run([sys.executable, "-m", "chequeguard", "init-db"], env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("DATASET_ROOT", result.stderr)
        self.assertFalse(self.settings.paths.database.exists())

    def test_streamlit_page_renders_and_reruns_without_models(self) -> None:
        from streamlit.testing.v1 import AppTest
        import chequeguard.ui.app as ui
        ui.get_application.clear()
        self.addCleanup(ui.get_application.clear)
        before = set(sys.modules)
        with patch.dict(os.environ, self.environment(), clear=True):
            page = AppTest.from_file(str(Path(ui.__file__)), default_timeout=30).run()
            self.assertEqual(len(page.exception), 0)
            self.assertEqual(page.radio[0].value, "خانه")
            self.assertIn("OCR", page.warning[0].value)
            page.run()
            self.assertEqual(len(page.exception), 0)
            self.assertIn("OCR", page.warning[0].value)
        self.assertFalse({"torch", "transformers", "paddle"} & (set(sys.modules) - before))
