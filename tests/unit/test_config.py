from dataclasses import FrozenInstanceError
from pathlib import Path
import os
from unittest.mock import patch

from chequeguard.config import Settings
from chequeguard.core.errors import ConfigurationError, StartupError
from chequeguard.core.startup import prepare_paths
from tests.support import InfrastructureTestCase


class ConfigurationTests(InfrastructureTestCase):
    def test_defaults_are_immutable_and_loading_has_no_directory_side_effects(self) -> None:
        settings = Settings.from_env({}, base_dir=self.root / "uncreated")
        self.assertEqual(settings.cpu_threads, 2)
        self.assertTrue(settings.offline)
        self.assertFalse(settings.paths.outputs.exists())
        with self.assertRaises(FrozenInstanceError):
            settings.cpu_threads = 3  # type: ignore[misc]

    def test_explicit_and_process_environment_overrides(self) -> None:
        with patch.dict(os.environ, {"CPU_THREADS": "3", "LOG_LEVEL": "warning"}, clear=True):
            settings = Settings.from_env(base_dir=self.root)
        self.assertEqual(settings.cpu_threads, 3)
        self.assertEqual(settings.log_level, "WARNING")
        self.assertEqual(Settings.from_env({"SQLITE_BUSY_TIMEOUT_MS": "1200"}, base_dir=self.root).sqlite_busy_timeout_ms, 1200)

    def test_invalid_configuration_is_rejected(self) -> None:
        for env in ({"CPU_THREADS": "0"}, {"CPU_THREADS": "bad"}, {"LOG_LEVEL": "TRACE"},
                    {"APP_OFFLINE": "maybe"}, {"APP_OFFLINE": "false"},
                    {"HF_HUB_OFFLINE": "0"}, {"CHEQUEGUARD_DEVICE": "cuda"},
                    {"OCR_MODE": "enabled"}, {"STREAMLIT_SERVER_PORT": "65536"},
                    {"SQLITE_BUSY_TIMEOUT_MS": "0"}, {"MODEL_CACHE_ROOT": ""}):
            with self.subTest(env=env), self.assertRaises(ConfigurationError):
                Settings.from_env(env, base_dir=self.root)

    def test_missing_and_malformed_defaults_fail(self) -> None:
        with self.assertRaises(ConfigurationError):
            Settings.from_env({}, config_path=self.root / "missing.toml")
        broken = self.root / "broken.toml"
        broken.write_text("[application\n", encoding="utf-8")
        with self.assertRaises(ConfigurationError):
            Settings.from_env({}, config_path=broken)

    def test_relative_paths_and_database_filename_resolve_portably(self) -> None:
        settings = Settings.from_env({"APP_DATA_ROOT": "state", "DB_ROOT": "db", "SQLITE_PATH": "app.sqlite3"}, base_dir=self.root)
        self.assertEqual(settings.paths.database, self.root / "state" / "db" / "app.sqlite3")
        self.assertTrue(all(isinstance(path, Path) and path.is_absolute() for path in settings.paths.writable_directories))

    def test_dataset_and_writable_storage_cannot_overlap(self) -> None:
        for env in ({"DATASET_ROOT": "outputs"}, {"DATASET_ROOT": "outputs/subdir"},
                    {"MODEL_CACHE_ROOT": "datasets/models"}, {"LOG_ROOT": "../other"},
                    {"MODEL_CACHE_ROOT": "database"}, {"CACHE_ROOT": "outputs/cache"},
                    {"SQLITE_PATH": "../escaped.sqlite3"}):
            with self.subTest(env=env), self.assertRaises(ConfigurationError):
                Settings.from_env(env, base_dir=self.root)

    def test_symlink_cannot_escape_database_root(self) -> None:
        db_root = self.settings.paths.database_root
        db_root.mkdir(parents=True)
        (db_root / "link").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ConfigurationError):
            Settings.from_env({"SQLITE_PATH": "link/escaped.sqlite3"}, base_dir=self.root)

    def test_prepare_paths_preserves_dataset_and_creates_writable_roots(self) -> None:
        source = self.settings.paths.datasets / "synthetic.txt"
        source.write_text("fixture only", encoding="utf-8")
        prepare_paths(self.settings)
        self.assertEqual(source.read_text(), "fixture only")
        self.assertTrue(all(path.is_dir() for path in self.settings.paths.writable_directories))

    def test_missing_dataset_is_not_created_implicitly(self) -> None:
        self.settings.paths.datasets.rmdir()
        with self.assertRaises(StartupError):
            prepare_paths(self.settings)
        self.assertFalse(self.settings.paths.datasets.exists())
