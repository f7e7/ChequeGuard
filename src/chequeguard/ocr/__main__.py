"""Run the selected OCR runtime's model-free compatibility probe."""

import json
from dataclasses import asdict

from .runtime import probe_paddle_cpu

if __name__ == "__main__":
    result = probe_paddle_cpu()
    print(json.dumps(asdict(result), ensure_ascii=False))
    raise SystemExit(0 if result.status == "ready" else 1)
