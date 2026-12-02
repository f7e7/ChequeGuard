"""Expected infrastructure errors with safe, actionable messages."""


class ChequeGuardError(Exception):
    """Base class for expected application failures."""


class ConfigurationError(ChequeGuardError):
    """Invalid settings or unsafe filesystem configuration."""


class StartupError(ChequeGuardError):
    """Required application directories or logging cannot be initialized."""


class StorageError(ChequeGuardError):
    """Database initialization or a database operation failed."""
