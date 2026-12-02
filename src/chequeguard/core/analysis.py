"""Local analysis coordination, separate from the UI and model implementations."""

import json
import logging
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image

from chequeguard.core.errors import ChequeGuardError
from chequeguard.core.startup import Application
from chequeguard.decision import Submission, decide
from chequeguard.multimodal.blip_captioner import CaptionReport
from chequeguard.multimodal.clip_analyzer import ClipReport, ClipScore
from chequeguard.preprocessing import preprocess_document
from chequeguard.preprocessing.intake import load_image
from chequeguard.storage.analyses import AnalysisHistory, SavedAnalysis

_LOG = logging.getLogger("chequeguard")
_TIMEOUT_SECONDS = 180


class AnalysisBusy(ChequeGuardError):
    """The single local inference slot is occupied."""


@dataclass(frozen=True)
class DocumentPreview:
    original_jpeg: bytes
    processed_jpeg: bytes
    image_sha256: str
    quality_flags: tuple[str, ...]


def _thumbnail(image: Image.Image) -> bytes:
    image.thumbnail((1280, 900))
    output = BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=87)
    return output.getvalue()


def preview_document(data: bytes) -> DocumentPreview:
    result = preprocess_document(data)
    _, original = load_image(data)
    return DocumentPreview(_thumbnail(original), _thumbnail(Image.fromarray(result.variants["enhanced"])),
                           result.original.sha256, result.geometry_flags + result.quality["enhanced"].flags)


@contextmanager
def _slot(path: Path):
    with path.open("a+b") as handle:
        try:
            flock(handle, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise AnalysisBusy("Another analysis is running") from exc
        yield


def _run_model(stage: str, wire: bytes) -> dict[str, Any]:
    try:
        result = subprocess.run([sys.executable, "-m", "chequeguard.core.model_worker", stage],
                                input=wire, capture_output=True, timeout=_TIMEOUT_SECONDS, check=False)
        if result.returncode == 0:
            payload = json.loads(result.stdout)
            if payload["status"] in {"complete", "unavailable", "input_rejected", "failed"}:
                return payload
        _LOG.warning("Local model worker failed: stage=%s returncode=%s", stage, result.returncode)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except (OSError, ValueError, KeyError, TypeError):
        _LOG.warning("Could not read local worker result: stage=%s", stage)
    return {"status": "failed"}


def analyze_document(application: Application, data: bytes, submission: Submission,
                     progress: Callable[[str], None]) -> SavedAnalysis:
    """Run fresh, bounded model children serially and save a completed evidence snapshot."""
    with _slot(application.settings.paths.database_root / "analysis.lock"):
        start = perf_counter()
        progress("preprocess")
        processed = preprocess_document(data)
        stages: dict[str, str] = {"ocr": "unavailable"}
        progress("ocr")
        clip = blip = None
        # Private pipe only: no uploads or descriptions on disk, in argv or in logs.
        description = json.dumps({"description": submission.description}, ensure_ascii=False).encode("utf-8")
        wire = description + b"\n" + processed.original.data
        progress("clip")
        if submission.description.strip():
            result = _run_model("clip", wire)
            stages["clip"] = result["status"]
            if stages["clip"] == "complete":
                values = result["report"].copy()
                values["scores"] = tuple(ClipScore(**score) for score in values["scores"])
                clip = ClipReport(**values)
        else:
            stages["clip"] = "no_description"
        progress("blip")
        result = _run_model("blip", wire)
        stages["blip"] = result["status"]
        if stages["blip"] == "complete":
            blip = CaptionReport(**result["report"])
        progress("decision")
        decision = decide(processed.original.sha256, submission, clip=clip, blip=blip)
        evidence = {"version": 1, "decision": asdict(decision), "stages": stages, "ocr_regions": [],
                    "elapsed_ms": (perf_counter() - start) * 1000}
        progress("save")
        return AnalysisHistory(application.database).save(evidence)
