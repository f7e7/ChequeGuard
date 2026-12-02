from dataclasses import replace
import logging

from chequeguard.core.logging import configure_logging
from chequeguard.core.startup import prepare_paths
from tests.support import InfrastructureTestCase


class LoggingTests(InfrastructureTestCase):
    def test_repeated_configuration_writes_one_utf8_record(self) -> None:
        prepare_paths(self.settings)
        root_handlers = list(logging.getLogger().handlers)
        logger = configure_logging(self.settings)
        configure_logging(self.settings)
        logger.info("synthetic نمونه")
        text = (self.settings.paths.logs / "chequeguard.log").read_text(encoding="utf-8")
        self.assertEqual(text.count("synthetic نمونه"), 1)
        self.assertIn("Z INFO chequeguard", text)
        self.assertEqual(len([h for h in logger.handlers if getattr(h, '_chequeguard_owned', False)]), 2)
        self.assertEqual(logging.getLogger().handlers, root_handlers)

    def test_rotation_and_level_are_bounded(self) -> None:
        prepare_paths(self.settings)
        logger = configure_logging(replace(self.settings, log_level="WARNING", log_max_bytes=1024, log_backup_count=2))
        logger.info("filtered")
        for _ in range(25):
            logger.warning("synthetic " + "x" * 200)
        files = list(self.settings.paths.logs.glob("chequeguard.log*"))
        self.assertLessEqual(len(files), 3)
        self.assertNotIn("filtered", "".join(path.read_text() for path in files))
