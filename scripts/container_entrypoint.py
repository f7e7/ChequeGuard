"""Container-only environment launcher; no document analysis features."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def main() -> None:
    try:
        threads = int(os.environ.get("CPU_THREADS", "2"))
        if not 1 <= threads <= 64:
            raise ValueError
    except ValueError:
        raise SystemExit("CPU_THREADS must be an integer between 1 and 64")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    if os.environ.get("CHEQUEGUARD_DEVICE", "cpu") != "cpu":
        raise SystemExit("This environment supports CPU only")
    command = sys.argv[1:] or ["serve"]
    root = Path(__file__).resolve().parent
    if command[0] == "serve":
        argv = [sys.executable, "-m", "streamlit", "run", str(root / "environment_ui.py"),
                "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true",
                "--browser.gatherUsageStats=false", "--server.fileWatcherType=none"]
    elif command[0] == "check":
        argv = [sys.executable, str(root / "check_environment.py"), *command[1:]]
    else:
        # Docker-based tooling and diagnostic commands, without a shell wrapper.
        argv = command
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
