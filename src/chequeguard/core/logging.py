"""Application-scoped UTC console and bounded rotating-file logging."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import time

from chequeguard.config import Settings
from chequeguard.core.errors import StartupError


def configure_logging(settings: Settings) -> logging.Logger:
    """Configure only owned handlers; repeated startup must not duplicate them."""
    logger = logging.getLogger("chequeguard")
    log_file = settings.paths.logs / "chequeguard.log"
    identity = (str(log_file), settings.log_level, settings.log_max_bytes, settings.log_backup_count)
    owned = [handler for handler in logger.handlers if getattr(handler, "_chequeguard_owned", False)]
    if getattr(logger, "_chequeguard_config", None) == identity and len(owned) == 2:
        return logger
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(name)s: %(message)s")
    formatter.converter = time.gmtime
    console = logging.StreamHandler()
    try:
        file_handler = RotatingFileHandler(
            log_file, maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count, encoding="utf-8",
        )
    except OSError as exc:
        console.close()
        raise StartupError("Cannot open the application log in OUTPUT_ROOT") from exc
    for handler in (console, file_handler):
        handler.setFormatter(formatter)
        handler._chequeguard_owned = True  # type: ignore[attr-defined]
    for handler in owned:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(settings.log_level)
    logger.propagate = False
    logger.addHandler(console)
    logger.addHandler(file_handler)
    logger._chequeguard_config = identity  # type: ignore[attr-defined]
    return logger
