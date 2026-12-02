"""Compatibility shim for the Stage 4 container launcher."""

from chequeguard.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
