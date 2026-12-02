"""Offline BLIP Base captions as supplementary image evidence."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Protocol

from PIL.Image import Image

from chequeguard.preprocessing.intake import load_image

BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"
BLIP_REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"
DEFAULT_MAX_NEW_TOKENS = 16
MAX_NEW_TOKENS = 32
_WEIGHTS_FILE = "pytorch_model.bin"
_WEIGHTS_BYTES = 989_820_849
_WEIGHTS_DIGEST = "d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767"
_FILES = (
    _WEIGHTS_FILE, "config.json", "preprocessor_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
)


class BlipUnavailable(RuntimeError):
    """The local pinned BLIP checkpoint could not be loaded."""


class BlipInferenceError(RuntimeError):
    """The loaded model could not produce a usable caption."""


@dataclass(frozen=True)
class BlipAvailability:
    cached: bool
    reason: str
    model_id: str = BLIP_MODEL_ID
    revision: str = BLIP_REVISION


@dataclass(frozen=True)
class CaptionReport:
    model_id: str
    revision: str
    image_sha256: str
    caption: str
    max_new_tokens: int
    generated_tokens: int
    hit_token_limit: bool
    cache_hit: bool
    load_ms: float
    preprocessing_ms: float
    inference_ms: float
    total_ms: float


@dataclass(frozen=True)
class _GeneratedCaption:
    text: str
    tokens: int
    ended: bool


class _CaptionBackend(Protocol):
    def prepare(self, image: Image) -> Any: ...

    def generate(self, inputs: Any, max_new_tokens: int) -> _GeneratedCaption: ...


def _snapshot(cache_dir: Path | None, *, acquire: bool = False) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        root = Path(snapshot_download(
            BLIP_MODEL_ID, revision=BLIP_REVISION, cache_dir=cache_dir,
            allow_patterns=list(_FILES), local_files_only=not acquire, token=False, max_workers=3,
        ))
        missing = [file for file in _FILES if not (root / file).is_file() or not (root / file).stat().st_size]
        if missing:
            raise BlipUnavailable(f"Local BLIP checkpoint incomplete: {', '.join(missing)}")
        if (root / _WEIGHTS_FILE).stat().st_size != _WEIGHTS_BYTES:
            raise BlipUnavailable("Local BLIP weight file has an unexpected size")
    except LocalEntryNotFoundError as exc:
        raise BlipUnavailable("Pinned BLIP checkpoint is missing from the local cache") from exc
    except OSError as exc:
        raise BlipUnavailable("Cannot read the local BLIP cache") from exc
    return root


def check_blip_availability(cache_dir: Path | None = None) -> BlipAvailability:
    """Check cached file presence and size without downloading or initializing the model."""
    try:
        _snapshot(cache_dir)
    except BlipUnavailable as exc:
        return BlipAvailability(False, str(exc))
    return BlipAvailability(True, "Pinned files are cached; cold loading verifies weights and runtime")


def _verify_weights(root: Path) -> None:
    try:
        with (root / _WEIGHTS_FILE).open("rb") as file:
            observed = file_digest(file, "sha256").hexdigest()
    except OSError as exc:
        raise BlipUnavailable("Cannot verify the local BLIP weight file") from exc
    if observed != _WEIGHTS_DIGEST:
        raise BlipUnavailable("BLIP weights failed SHA-256 verification")


def acquire_blip_model(cache_dir: Path | None = None) -> Path:
    """Explicitly download the pinned published files and verify the weight digest."""
    root = _snapshot(cache_dir, acquire=True)
    _verify_weights(root)
    return root


class _TorchCaptionBackend:
    def __init__(self, torch: Any, processor: Any, model: Any) -> None:
        self._torch, self._processor, self._model = torch, processor, model

    def prepare(self, image: Image) -> Any:
        return self._processor(images=image, return_tensors="pt")

    def generate(self, inputs: Any, max_new_tokens: int) -> _GeneratedCaption:
        with self._torch.inference_mode():
            sequence = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False, use_cache=True,
            )[0]
        # Unprompted BLIP starts with one decoder token; [SEP] terminates generation.
        tokens = sequence.tolist()
        eos = self._model.config.text_config.sep_token_id
        return _GeneratedCaption(
            self._processor.decode(sequence, skip_special_tokens=True).strip(),
            len(tokens) - 1, bool(len(tokens) > 1 and tokens[-1] == eos),
        )


def _load_backend(cache_dir: Path | None, cpu_threads: int) -> _CaptionBackend:
    root = _snapshot(cache_dir)
    _verify_weights(root)
    try:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        torch.set_num_threads(cpu_threads)
        processor = BlipProcessor.from_pretrained(root, local_files_only=True, use_fast=False)
        # The official pinned release supplies .bin only. Verify its digest before
        # deserializing and explicitly require the restricted weights-only loader.
        model, loading = BlipForConditionalGeneration.from_pretrained(
            root, local_files_only=True, use_safetensors=False, weights_only=True,
            dtype=torch.float32, output_loading_info=True,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise BlipUnavailable(f"Could not initialize pinned BLIP on CPU: {type(exc).__name__}") from exc
    if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise BlipUnavailable("Published BLIP checkpoint did not fully initialize the captioning model")
    return _TorchCaptionBackend(torch, processor, model.eval())


def _generation_limit(value: int) -> int:
    if type(value) is not int or not 1 <= value <= MAX_NEW_TOKENS:
        raise ValueError(f"max_new_tokens must be an integer from 1 through {MAX_NEW_TOKENS}")
    return value


class BlipCaptioner:
    """Reuse a single CPU model in a serial worker and cache short caption results."""

    def __init__(
        self, cache_dir: Path | None = None, *, cpu_threads: int = 2,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, cache_entries: int = 32,
    ) -> None:
        if cpu_threads < 1 or cache_entries < 0:
            raise ValueError("cpu_threads must be positive and cache_entries nonnegative")
        self._cache_dir, self._threads, self._capacity = cache_dir, cpu_threads, cache_entries
        self._limit = _generation_limit(max_new_tokens)
        self._backend: _CaptionBackend | None = None
        self._captions: OrderedDict[tuple[str, int], _GeneratedCaption] = OrderedDict()
        self._lock = Lock()

    def caption(self, image_bytes: bytes, *, max_new_tokens: int | None = None) -> CaptionReport:
        """Generate an image-only caption under the fixed greedy decoding policy."""
        started = perf_counter()
        limit = self._limit if max_new_tokens is None else _generation_limit(max_new_tokens)
        with self._lock:
            tick = perf_counter()
            digest = sha256(image_bytes).hexdigest()
            key = (digest, limit)
            hit = key in self._captions
            load_ms = preprocessing_ms = inference_ms = 0.0
            if hit:
                self._captions.move_to_end(key)
                result = self._captions[key]
            else:
                _, image = load_image(image_bytes)
                preprocessing_ms = (perf_counter() - tick) * 1000
                if self._backend is None:
                    tick = perf_counter()
                    self._backend = _load_backend(self._cache_dir, self._threads)
                    load_ms = (perf_counter() - tick) * 1000
                tick = perf_counter()
                try:
                    inputs = self._backend.prepare(image)
                except (RuntimeError, ValueError) as exc:
                    raise BlipInferenceError("BLIP image preprocessing failed") from exc
                preprocessing_ms += (perf_counter() - tick) * 1000
                tick = perf_counter()
                try:
                    result = self._backend.generate(inputs, limit)
                except (RuntimeError, ValueError) as exc:
                    raise BlipInferenceError("BLIP caption generation failed") from exc
                inference_ms = (perf_counter() - tick) * 1000
                if not result.text.strip() or not 1 <= result.tokens <= limit:
                    raise BlipInferenceError("BLIP produced an empty caption or invalid token count")
                if self._capacity:
                    self._captions[key] = result
                    if len(self._captions) > self._capacity:
                        self._captions.popitem(last=False)
            return CaptionReport(
                BLIP_MODEL_ID, BLIP_REVISION, digest, result.text, limit, result.tokens,
                not result.ended and result.tokens == limit, hit, load_ms, preprocessing_ms, inference_ms,
                (perf_counter() - started) * 1000,
            )
