"""Docker/application entry point: python -m chequeguard."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

from chequeguard import __version__
from chequeguard.config import Settings
from chequeguard.core.errors import ChequeGuardError
from chequeguard.core.health import infrastructure_health, server_alive
from chequeguard.core.startup import configure_runtime, initialize_application
from chequeguard.storage import Database


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        # Preserve Stage 4 Docker-based tooling commands; no shell interpolation.
        if arguments and arguments[0] in {"python", "python3"}:
            configure_runtime(Settings.from_env())
            os.execvp(arguments[0], arguments)
        if arguments and arguments[0] == "check":
            configure_runtime(Settings.from_env())
            script = Path(__file__).resolve().parents[2] / "scripts" / "check_environment.py"
            os.execv(sys.executable, [sys.executable, str(script), *arguments[1:]])
        parser = argparse.ArgumentParser(description="ChequeGuard CPU-only application")
        parser.add_argument("--version", action="version", version=__version__)
        parser.add_argument("command", choices=("serve", "init-db", "status", "health"), nargs="?", default="serve")
        args = parser.parse_args(arguments)
        settings = Settings.from_env()
        if args.command == "health":
            return 0 if server_alive(settings.server_port) else 1
        if args.command == "status":
            status = infrastructure_health(settings, Database(settings.paths.database, settings.sqlite_busy_timeout_ms))
            print(json.dumps(status.to_dict()))
            return 0 if status.ready else 1
        application = initialize_application(settings)
        if args.command == "init-db":
            print(json.dumps(application.status().to_dict()))
            return 0
        app_file = Path(__file__).resolve().parent / "ui" / "app.py"
        os.execv(sys.executable, [
            sys.executable, "-m", "streamlit", "run", str(app_file),
            f"--server.address={settings.server_address}", f"--server.port={settings.server_port}",
            "--server.headless=true", "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
            "--server.maxUploadSize=10", "--client.toolbarMode=minimal", "--client.showErrorDetails=none",
            "--server.enableXsrfProtection=true", "--server.enableCORS=true", "--logger.hideWelcomeMessage=true",
            "--theme.base=light", "--theme.primaryColor=#176e64",
        ])
    except ChequeGuardError as exc:
        print(f"ChequeGuard: {exc}", file=sys.stderr)
        return 2
    except Exception:
        logging.getLogger("chequeguard").exception("Unexpected infrastructure startup failure")
        print("ChequeGuard: unexpected startup failure; inspect the application log", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
