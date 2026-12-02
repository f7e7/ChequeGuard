import sys
from unittest.mock import patch

from chequeguard.__main__ import main
from chequeguard.config import Settings
from chequeguard.core.errors import StartupError
from chequeguard.core.health import infrastructure_health
from chequeguard.core.startup import initialize_application
from chequeguard.storage import Database
from tests.support import InfrastructureTestCase


class StartupTests(InfrastructureTestCase):
    def test_startup_is_idempotent_without_models(self) -> None:
        before = set(sys.modules)
        first = initialize_application(self.settings)
        second = initialize_application(self.settings)
        self.assertTrue(first.status().ready)
        self.assertTrue(second.status().ready)
        self.assertFalse(second.status().analysis_available)
        self.assertFalse(second.status().ocr_available)
        self.assertFalse(second.status().models_loaded)
        self.assertFalse({"torch", "transformers", "paddle", "sentence_transformers"} & (set(sys.modules) - before))

    def test_readiness_does_not_initialize_storage(self) -> None:
        status = infrastructure_health(self.settings, Database(self.settings.paths.database))
        self.assertFalse(status.ready)
        self.assertFalse(self.settings.paths.database.exists())

    def test_cli_initialization_and_failure_codes(self) -> None:
        with patch.object(Settings, "from_env", return_value=self.settings):
            self.assertEqual(main(["init-db"]), 0)
            self.assertEqual(main(["status"]), 0)
        with patch.object(Settings, "from_env", side_effect=StartupError("synthetic configuration failure")):
            self.assertEqual(main(["init-db"]), 2)

    def test_cli_health_does_not_initialize_application(self) -> None:
        with patch.object(Settings, "from_env", return_value=self.settings), \
             patch("chequeguard.__main__.server_alive", return_value=True), \
             patch("chequeguard.__main__.initialize_application") as initialize:
            self.assertEqual(main(["health"]), 0)
            initialize.assert_not_called()
