"""Explicit application initialization, without loading model weights."""

from __future__ import annotations

from dataclasses import dataclass
import os
import tempfile

from chequeguard.config import Settings
from chequeguard.core.errors import StartupError
from chequeguard.core.health import InfrastructureHealth, infrastructure_health
from chequeguard.core.logging import configure_logging
from chequeguard.storage import Database


@dataclass(frozen=True)
class Application:
    settings: Settings
    database: Database

    def status(self) -> InfrastructureHealth:
        return infrastructure_health(self.settings, self.database)


def configure_runtime(settings: Settings) -> None:
    for name in ("OPENCV_FOR_THREADS_NUM", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(settings.cpu_threads)
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
    })


def prepare_paths(settings: Settings) -> None:
    """Create/check writable roots; never create or modify a dataset directory."""
    if not settings.paths.datasets.is_dir():
        raise StartupError("DATASET_ROOT must reference an existing readable directory")
    try:
        # Opening the iterator also verifies access without traversing private data.
        with os.scandir(settings.paths.datasets):
            pass
        for path in settings.paths.writable_directories:
            path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=path) as handle:
                handle.write(b"startup probe")
    except OSError as exc:
        raise StartupError("Cannot access configured storage; check mounted directories and permissions") from exc


def initialize_application(settings: Settings | None = None) -> Application:
    settings = settings or Settings.from_env()
    configure_runtime(settings)
    prepare_paths(settings)
    logger = configure_logging(settings)
    database = Database(settings.paths.database, settings.sqlite_busy_timeout_ms)
    database.initialize()
    application = Application(settings, database)
    if not application.status().ready:
        raise StartupError("Infrastructure readiness checks failed")
    logger.info("Application infrastructure initialized; schema=%d; device=cpu; ocr_available=false", database.check())
    return application
