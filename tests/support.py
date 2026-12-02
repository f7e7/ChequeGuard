"""Temporary storage/settings for isolated tests, never production volumes."""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile
import unittest

from chequeguard.config import Settings


class InfrastructureTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "datasets"
        self.dataset.mkdir()
        self.settings = Settings.from_env({}, base_dir=self.root)
        # Match the default root while keeping all paths in this unique temp tree.
        self.settings.paths.datasets.mkdir(parents=True)
        self.addCleanup(self.close_logging)

    @staticmethod
    def close_logging() -> None:
        logger = logging.getLogger("chequeguard")
        for handler in list(logger.handlers):
            if getattr(handler, "_chequeguard_owned", False):
                logger.removeHandler(handler)
                handler.close()
