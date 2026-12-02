"""Probe the native CPU runtime without importing Paddle into the caller."""

import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

PADDLE_VERSION = "3.3.0"
_READY = "chequeguard-paddle-cpu-ok"
_PROBE = f"""
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import paddle
paddle.set_device('cpu')
if (paddle.ones([1]) + 1).numpy().tolist() != [2.0]:
    raise RuntimeError('Unexpected CPU probe result')
print({_READY!r})
"""


@dataclass(frozen=True)
class RuntimeProbe:
    status: Literal["ready", "missing", "version_mismatch", "sigill", "timeout", "failed"]
    version: str | None = None
    returncode: int | None = None
    diagnostic: str = ""


class OCRUnavailable(RuntimeError):
    """The selected OCR engine cannot be used in the current environment."""


def probe_paddle_cpu(*, timeout_seconds: float = 30) -> RuntimeProbe:
    """Check the selected CPU wheel with oneDNN disabled and no model artifacts."""
    try:
        installed = version("paddlepaddle")
    except PackageNotFoundError:
        return RuntimeProbe("missing", diagnostic="Selected paddlepaddle CPU wheel is not installed")
    if installed != PADDLE_VERSION:
        return RuntimeProbe("version_mismatch", installed, diagnostic=f"Expected {PADDLE_VERSION}")
    try:
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", _PROBE],
            env={**os.environ, "FLAGS_use_mkldnn": "0", "OMP_NUM_THREADS": "1"},
            capture_output=True, text=True, errors="replace", timeout=timeout_seconds, check=False,
        )
    except subprocess.TimeoutExpired:
        return RuntimeProbe("timeout", installed, diagnostic=f"CPU probe exceeded {timeout_seconds}s")
    except OSError as exc:
        return RuntimeProbe("failed", installed, diagnostic=str(exc))
    if result.returncode == 0 and _READY in result.stdout.splitlines():
        return RuntimeProbe("ready", installed, 0)
    status = "sigill" if result.returncode == -signal.SIGILL else "failed"
    diagnostic = (result.stderr or result.stdout).strip()[:8192]
    return RuntimeProbe(status, installed, result.returncode, diagnostic)
