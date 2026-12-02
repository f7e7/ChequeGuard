"""Load immutable settings from packaged TOML defaults and environment overrides.

Compose reads the local .env file and explicitly forwards supported variables.
Python does not read arbitrary .env files or import any ML framework here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
import os
from pathlib import Path
import tomllib

from chequeguard.core.errors import ConfigurationError


def _integer(name: str, value: str, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    if not minimum <= number <= maximum:
        raise ConfigurationError(f"{name} must be between {minimum} and {maximum}")
    return number


def _boolean(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be a boolean")


def _path(value: str, base: Path, name: str) -> Path:
    if not value.strip():
        raise ConfigurationError(f"{name} must not be empty")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


@dataclass(frozen=True)
class Paths:
    models: Path
    cache: Path
    database_root: Path
    database: Path
    datasets: Path
    outputs: Path
    logs: Path

    @property
    def writable_directories(self) -> tuple[Path, ...]:
        return (self.models, self.cache, self.database_root, self.outputs, self.logs)


@dataclass(frozen=True)
class Settings:
    paths: Paths
    cpu_threads: int
    offline: bool
    device: str
    ocr_mode: str
    log_level: str
    log_max_bytes: int
    log_backup_count: int
    sqlite_busy_timeout_ms: int
    server_address: str
    server_port: int

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        base_dir: Path | None = None,
        config_path: Path | None = None,
    ) -> Settings:
        env = os.environ if environ is None else environ
        base = (base_dir or Path.cwd()).resolve()
        default_file = Path(__file__).resolve().parents[3] / "configs" / "defaults.toml"
        source = config_path or default_file
        try:
            with source.open("rb") as handle:
                defaults = tomllib.load(handle)
            app, db = defaults["application"], defaults["sqlite"]
            root_default = defaults["paths"]["root"]
        except (OSError, KeyError, tomllib.TOMLDecodeError, TypeError) as exc:
            raise ConfigurationError("Cannot read valid application defaults") from exc

        def value(name: str, default: object) -> str:
            return env.get(name, str(default))

        try:
            root = _path(value("APP_DATA_ROOT", root_default), base, "APP_DATA_ROOT")
            models = _path(value("MODEL_CACHE_ROOT", "models"), root, "MODEL_CACHE_ROOT")
            cache = _path(value("CACHE_ROOT", "cache"), root, "CACHE_ROOT")
            database_root = _path(value("DB_ROOT", "database"), root, "DB_ROOT")
            database = _path(value("SQLITE_PATH", "chequeguard.sqlite3"), database_root, "SQLITE_PATH")
            datasets = _path(value("DATASET_ROOT", "datasets"), root, "DATASET_ROOT")
            outputs = _path(value("OUTPUT_ROOT", "outputs"), root, "OUTPUT_ROOT")
            logs = _path(value("LOG_ROOT", "logs"), outputs, "LOG_ROOT")
            if not database.is_relative_to(database_root) or database == database_root:
                raise ConfigurationError("SQLITE_PATH must be a file inside DB_ROOT")
            if not logs.is_relative_to(outputs):
                raise ConfigurationError("LOG_ROOT must be inside OUTPUT_ROOT")
            writable = (models, cache, database_root, outputs, logs)
            if any(left.is_relative_to(right) or right.is_relative_to(left)
                   for left, right in combinations((models, cache, database_root, outputs), 2)):
                raise ConfigurationError("Model, cache, database and output roots must not overlap")
            if any(path == datasets or path.is_relative_to(datasets) or datasets.is_relative_to(path)
                   for path in writable):
                raise ConfigurationError("Writable roots must not overlap DATASET_ROOT")
            if database in writable:
                raise ConfigurationError("SQLITE_PATH must not be a directory root")
            offline = _boolean("APP_OFFLINE", value("APP_OFFLINE", app["offline"]))
            if not offline:
                raise ConfigurationError("Online mode is not implemented; APP_OFFLINE must be true")
            for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                if name in env and not _boolean(name, env[name]):
                    raise ConfigurationError(f"{name} conflicts with APP_OFFLINE")
            device = value("CHEQUEGUARD_DEVICE", app["device"]).strip().lower()
            if device != "cpu":
                raise ConfigurationError("Only CPU execution is supported")
            ocr_mode = value("OCR_MODE", app["ocr_mode"]).strip().lower()
            if ocr_mode != "unavailable":
                raise ConfigurationError("OCR is unavailable in this validated environment")
            log_level = value("LOG_LEVEL", app["log_level"]).strip().upper()
            if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
                raise ConfigurationError("LOG_LEVEL is not supported")
            address = value("STREAMLIT_SERVER_ADDRESS", app["server_address"]).strip()
            if not address or any(char.isspace() for char in address):
                raise ConfigurationError("STREAMLIT_SERVER_ADDRESS is invalid")
            return cls(
                paths=Paths(models, cache, database_root, database, datasets, outputs, logs),
                cpu_threads=_integer("CPU_THREADS", value("CPU_THREADS", app["cpu_threads"]), 1, 64),
                offline=offline, device=device, ocr_mode=ocr_mode, log_level=log_level,
                log_max_bytes=_integer("LOG_MAX_BYTES", value("LOG_MAX_BYTES", app["log_max_bytes"]), 1024, 100_000_000),
                log_backup_count=_integer("LOG_BACKUP_COUNT", value("LOG_BACKUP_COUNT", app["log_backup_count"]), 1, 10),
                sqlite_busy_timeout_ms=_integer("SQLITE_BUSY_TIMEOUT_MS", value("SQLITE_BUSY_TIMEOUT_MS", db["busy_timeout_ms"]), 1, 60_000),
                server_address=address,
                server_port=_integer("STREAMLIT_SERVER_PORT", value("STREAMLIT_SERVER_PORT", app["server_port"]), 1, 65535),
            )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ConfigurationError("Invalid application settings or paths") from exc
