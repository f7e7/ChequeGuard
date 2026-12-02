"""Small explicit SQLite lifecycle, with idempotent transactional schema creation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from chequeguard.core.errors import StorageError


SCHEMA_VERSION = 2


@dataclass(frozen=True)
class Database:
    path: Path
    busy_timeout_ms: int = 5000

    @contextmanager
    def connection(self, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
        """Always close; readonly probes never create a database file."""
        connection: sqlite3.Connection | None = None
        try:
            target = self.path.as_uri() + "?mode=ro" if readonly else str(self.path)
            connection = sqlite3.connect(
                target, uri=readonly, timeout=self.busy_timeout_ms / 1000,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
            yield connection
        except sqlite3.Error as exc:
            raise StorageError("SQLite operation failed; check database access and schema") from exc
        finally:
            if connection is not None:
                connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def initialize(self) -> None:
        """Run additive migrations; never drop or replace user tables."""
        with self.connection() as connection:
            # Refuse unknown/newer databases before changing their journal mode.
            self._initialization_version(connection)
            if connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise StorageError("SQLite WAL mode is required on a local persistent volume")
            connection.execute("BEGIN IMMEDIATE")
            try:
                version = self._initialization_version(connection)
                if version == 0:
                    connection.execute(
                        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
                    )
                    connection.execute(
                        "CREATE TABLE app_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                    )
                    connection.execute(
                        "INSERT INTO schema_migrations VALUES (?, ?)",
                        (1, datetime.now(timezone.utc).isoformat()),
                    )
                    connection.execute("INSERT INTO app_metadata VALUES (?, ?)", ("application", "ChequeGuard"))
                if version < 2:
                    connection.execute("""
                        CREATE TABLE analysis_results (
                            id TEXT PRIMARY KEY,
                            created_at TEXT NOT NULL,
                            classification TEXT NOT NULL CHECK(classification IN ('consistent','inconsistent','uncertain')),
                            evidence_json TEXT NOT NULL
                        )
                    """)
                    connection.execute("CREATE INDEX analysis_results_order ON analysis_results(created_at DESC, id DESC)")
                    connection.execute("INSERT INTO schema_migrations VALUES (?, ?)",
                                       (2, datetime.now(timezone.utc).isoformat()))
                    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._validate_schema(connection, SCHEMA_VERSION)
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    @classmethod
    def _initialization_version(cls, connection: sqlite3.Connection) -> int:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise StorageError("Database schema is newer than this application; refusing downgrade")
        if version == 0:
            existing = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if existing:
                raise StorageError("Unversioned database contains tables; refusing to overwrite it")
        else:
            cls._validate_schema(connection, version)
        return int(version)

    @staticmethod
    def _validate_schema(connection: sqlite3.Connection, version: int) -> None:
        migration = connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        application = connection.execute("SELECT value FROM app_metadata WHERE key='application'").fetchone()
        if migration != version or application is None or application[0] != "ChequeGuard":
            raise StorageError("Database infrastructure metadata is not valid")
        if version >= 2:
            connection.execute("SELECT id, created_at, classification, evidence_json FROM analysis_results LIMIT 0")

    def check(self) -> int:
        """Read-only infrastructure readiness, not a document-data integrity audit."""
        with self.connection(readonly=True) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise StorageError("Database schema is not initialized for this application")
            self._validate_schema(connection, version)
            return version
