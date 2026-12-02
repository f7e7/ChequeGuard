import sqlite3

from chequeguard.core.errors import StorageError
from chequeguard.core.startup import prepare_paths
from chequeguard.storage import Database
from tests.support import InfrastructureTestCase


class DatabaseTests(InfrastructureTestCase):
    def setUp(self) -> None:
        super().setUp()
        prepare_paths(self.settings)
        self.database = Database(self.settings.paths.database, 1200)

    def test_initialization_is_idempotent_and_preserves_metadata(self) -> None:
        self.database.initialize()
        with self.database.transaction() as connection:
            connection.execute("INSERT INTO app_metadata VALUES (?, ?)", ("fixture", "نمونه"))
        self.database.initialize()
        self.assertEqual(self.database.check(), 2)
        with self.database.connection(readonly=True) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0], 2)
            self.assertEqual(connection.execute("SELECT value FROM app_metadata WHERE key='fixture'").fetchone()[0], "نمونه")
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertEqual(connection.execute("PRAGMA busy_timeout").fetchone()[0], 1200)

    def test_existing_version_one_preserves_metadata_during_upgrade(self) -> None:
        with self.database.transaction() as connection:
            connection.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
            connection.execute("CREATE TABLE app_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute("INSERT INTO schema_migrations VALUES (1, 'fixture')")
            connection.execute("INSERT INTO app_metadata VALUES ('application', 'ChequeGuard'), ('fixture', 'نمونه')")
            connection.execute("PRAGMA user_version=1")
        self.database.initialize()
        self.assertEqual(self.database.check(), 2)
        with self.database.connection(readonly=True) as connection:
            self.assertEqual(connection.execute("SELECT value FROM app_metadata WHERE key='fixture'").fetchone()[0], "نمونه")
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM analysis_results").fetchone()[0], 0)

    def test_connections_close_and_are_per_operation(self) -> None:
        self.database.initialize()
        with self.database.connection() as first:
            pass
        with self.assertRaises(sqlite3.ProgrammingError):
            first.execute("SELECT 1")
        with self.database.connection() as second:
            self.assertIsNot(first, second)

    def test_transaction_rolls_back_on_error(self) -> None:
        self.database.initialize()
        with self.assertRaises(ValueError):
            with self.database.transaction() as connection:
                connection.execute("INSERT INTO app_metadata VALUES ('rollback', 'test')")
                raise ValueError("synthetic failure")
        with self.database.connection(readonly=True) as connection:
            self.assertIsNone(connection.execute("SELECT * FROM app_metadata WHERE key='rollback'").fetchone())

    def test_missing_database_readiness_does_not_create_file(self) -> None:
        with self.assertRaises(StorageError):
            self.database.check()
        self.assertFalse(self.database.path.exists())

    def test_readonly_connection_rejects_writes(self) -> None:
        self.database.initialize()
        with self.assertRaises(StorageError):
            with self.database.connection(readonly=True) as connection:
                connection.execute("INSERT INTO app_metadata VALUES ('unexpected', 'write')")

    def test_unknown_database_and_newer_schema_are_not_overwritten(self) -> None:
        with self.database.connection() as connection:
            connection.execute("CREATE TABLE original (value TEXT)")
            connection.execute("INSERT INTO original VALUES ('preserve')")
            original_journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
        with self.assertRaises(StorageError):
            self.database.initialize()
        with self.database.connection() as connection:
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], original_journal)
            self.assertEqual(connection.execute("SELECT value FROM original").fetchone()[0], "preserve")
            connection.execute("PRAGMA user_version=999")
        with self.assertRaises(StorageError):
            self.database.initialize()
        with self.database.connection(readonly=True) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 999)
