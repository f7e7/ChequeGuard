"""Internal short-lived worker for one local model family; no Streamlit imports."""

import json
import sys
from dataclasses import asdict

from chequeguard.config import Settings
from chequeguard.multimodal.blip_captioner import BlipCaptioner, BlipInferenceError, BlipUnavailable
from chequeguard.multimodal.clip_analyzer import ClipAnalyzer, ClipInputError, ClipUnavailable


def main() -> None:
    stage, = sys.argv[1:]
    settings = Settings.from_env()
    request = json.loads(sys.stdin.buffer.readline())
    image = sys.stdin.buffer.read()
    try:
        if stage == "clip":
            result = ClipAnalyzer(cpu_threads=settings.cpu_threads).score(image, [request["description"]])
        elif stage == "blip":
            result = BlipCaptioner(cpu_threads=settings.cpu_threads).caption(image)
        else:
            raise ValueError("Unexpected model family")
    except (ClipUnavailable, BlipUnavailable):
        payload = {"status": "unavailable"}
    except ClipInputError:
        payload = {"status": "input_rejected"}
    except BlipInferenceError:
        payload = {"status": "failed"}
    else:
        payload = {"status": "complete", "report": asdict(result)}
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
