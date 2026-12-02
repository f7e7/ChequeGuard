"""Separate server liveness from infrastructure and analysis readiness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import urllib.request

from chequeguard.config import Settings
from chequeguard.core.errors import StorageError
from chequeguard.storage import Database


@dataclass(frozen=True)
class InfrastructureHealth:
    ready: bool
    checks: dict[str, bool]
    analysis_available: bool = False  # partial local analysis, not verified OCR/acceptance
    ocr_available: bool = False
    models_loaded: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def infrastructure_health(settings: Settings, database: Database) -> InfrastructureHealth:
    checks = {
        "datasets": settings.paths.datasets.is_dir() and os.access(settings.paths.datasets, os.R_OK | os.X_OK),
        "directories": all(path.is_dir() and os.access(path, os.W_OK | os.X_OK)
                           for path in settings.paths.writable_directories),
    }
    try:
        database.check()
        checks["database"] = True
    except StorageError:
        checks["database"] = False
    ready = all(checks.values())
    return InfrastructureHealth(ready=ready, checks=checks, analysis_available=ready)


def server_alive(port: int, timeout: float = 3.0) -> bool:
    try:
        # Bypass proxy environment variables for an explicitly local health check.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/_stcore/health", timeout=timeout) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False
