"""Local multilingual CLIP similarity using the published matching image tower."""

import math
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol, TypeVar

from PIL.Image import Image

from chequeguard.preprocessing.intake import load_image

from .checkpoint_integrity import CheckpointIntegrityError, verify_checkpoint

_DIMENSIONS = 512
_MAX_TOKENS = 128
_MAX_TEXT_CHARS = 8192
_MAX_CANDIDATES = 32


@dataclass(frozen=True)
class _Checkpoint:
    repo: str
    revision: str
    weights: tuple[tuple[str, str], ...]
    configs: tuple[tuple[str, str], ...]


_VISION = _Checkpoint(
    "sentence-transformers/clip-ViT-B-32", "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f",
    (("0_CLIPModel/model.safetensors", "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d"),),
    (
        ('0_CLIPModel/config.json', 'f77ab2f54a03090c5dcac397670c254c39cd7a311611cafb5a79de3b07cd13ff'),
        ('0_CLIPModel/preprocessor_config.json', '910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd'),
    ),
)
_TEXT = _Checkpoint(
    "sentence-transformers/clip-ViT-B-32-multilingual-v1", "58edf8cada9e398793dca955574a48cbb7f18be2",
    (("model.safetensors", "7b968c09938603158413ea2c91af82e82158ebb6db901a6cf97c28ce7d7ebc6d"),
     ("2_Dense/model.safetensors", "d12568dc7300970a4d3dbb49068ad16cd89b99840b74b026f8e48071e9414f74")),
    (
        ('config.json', 'edc12f518bfc445dedfe8a7c58374ea659525e0b6e67814686bd6cd57f90f8b3'),
        ('modules.json', 'f83ea5d68ac85ec15f650b350f0dc37b03d63abd60442f518e14c06f479beee6'),
        ('config_sentence_transformers.json', 'b8c64b5cece00d8424b4896ea75b512b6008576088497609dfeb6bd63e6d36b8'),
        ('sentence_bert_config.json', '70f4448f31320443fe3557cacea5abf2dcc4915dda8c80646bec9f3bb0aa5a1f'),
        ('tokenizer.json', '5b4e1a8171c81dfd666ae40265b9530c6e0b3d53923fe8ac493dcc84229adf81'),
        ('tokenizer_config.json', '8f66d0ad85be46afc77e0bbf48312cff326ddb9e7290926df96a8228d69a814e'),
        ('special_tokens_map.json', '303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3'),
        ('vocab.txt', 'fe0fda7c425b48c516fc8f160d594c8022a0808447475c1a7c6d6479763f310c'),
        ('1_Pooling/config.json', 'a37f83ada23e7887be6b88f4998927dbeac0038af301553c7cd5461413bf1a56'),
        ('2_Dense/config.json', '48f4dfaf605a6c2869cd200970e54911c6c15053781d2bdcf3e81e89e77662ed'),
    ),
)
_CHANNEL = "clip-vit-b32-multilingual-v1"
CLIP_IDENTITY = (_CHANNEL, _VISION.repo, _VISION.revision, _TEXT.repo, _TEXT.revision)
_Vector = tuple[float, ...]
_Cached = TypeVar("_Cached")


def prepare_clip_text(text: str) -> str:
    """Canonicalize the text whose UTF-8 digest is included with each score."""
    return unicodedata.normalize("NFC", text.strip())


class ClipUnavailable(RuntimeError):
    """The selected checkpoint pair is absent or does not meet the load contract."""


class ClipInputError(ValueError):
    """The requested input cannot be scored under this profile."""


@dataclass(frozen=True)
class ClipScore:
    candidate_index: int
    cosine_similarity: float
    tokens: int
    text_cache_hit: bool
    text_ms: float
    text_sha256: str


@dataclass(frozen=True)
class ClipReport:
    channel: str
    vision_id: str
    vision_revision: str
    text_id: str
    text_revision: str
    image_sha256: str
    scores: tuple[ClipScore, ...]
    load_ms: float
    image_ms: float
    image_cache_hit: bool
    total_ms: float


class _Encoder(Protocol):
    def image(self, image: Image) -> Sequence[float]: ...

    def text(self, text: str) -> tuple[Sequence[float], int]: ...


def _snapshot(spec: _Checkpoint, cache_dir: Path | None, *, acquire: bool = False) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    files = [name for name, _ in (*spec.configs, *spec.weights)]
    try:
        root = Path(snapshot_download(
            spec.repo, revision=spec.revision, cache_dir=cache_dir,
            local_files_only=not acquire, allow_patterns=files, token=False, max_workers=3,
        ))
    except LocalEntryNotFoundError as exc:
        raise ClipUnavailable(f"Local checkpoint missing: {spec.repo}@{spec.revision}") from exc
    try:
        verify_checkpoint(root, (*spec.configs, *spec.weights))
    except CheckpointIntegrityError as exc:
        raise ClipUnavailable(f"Local checkpoint failed integrity checks: {spec.repo}") from exc
    return root


def acquire_clip_models(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Explicit, separate asset acquisition. Ordinary inference is always local-only."""
    return _snapshot(_VISION, cache_dir, acquire=True), _snapshot(_TEXT, cache_dir, acquire=True)


class _TorchEncoder:
    def __init__(self, vision_dir: Path, text_dir: Path, cpu_threads: int) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        torch.set_num_threads(cpu_threads)
        self._torch = torch
        self._processor = CLIPImageProcessor.from_pretrained(vision_dir, local_files_only=True)
        self._vision, loading = CLIPVisionModelWithProjection.from_pretrained(
            vision_dir, local_files_only=True, use_safetensors=True,
            dtype=torch.float32, output_loading_info=True,
        )
        if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ClipUnavailable("Vision checkpoint did not fully initialize the projected image tower")
        config = self._vision.config
        if (config.image_size, config.patch_size, config.projection_dim, config.hidden_act) != (224, 32, 512, "quick_gelu"):
            raise ClipUnavailable("Unexpected CLIP image tower architecture")
        self._vision.eval()
        self._text = SentenceTransformer(
            str(text_dir), device="cpu", local_files_only=True, trust_remote_code=False,
            model_kwargs={"use_safetensors": True, "dtype": torch.float32},
        ).eval()
        if self._text.get_embedding_dimension() != _DIMENSIONS or self._text.max_seq_length != _MAX_TOKENS:
            raise ClipUnavailable("Unexpected multilingual text projection or token limit")

    def image(self, image: Image) -> Sequence[float]:
        with self._torch.inference_mode():
            inputs = self._processor(images=image, return_tensors="pt")
            return self._vision(**inputs).image_embeds[0].tolist()

    def text(self, text: str) -> tuple[Sequence[float], int]:
        with self._torch.inference_mode():
            features = self._text.tokenizer(text, truncation=False, return_tensors="pt")
            count = features["input_ids"].shape[1]
            if count > _MAX_TOKENS:
                raise ClipInputError(f"Text uses {count} tokens; limit is {_MAX_TOKENS}, including special tokens")
            return self._text(features)["sentence_embedding"][0].tolist(), count


def _load_encoder(cache_dir: Path | None, cpu_threads: int) -> _Encoder:
    vision_dir = _snapshot(_VISION, cache_dir) / "0_CLIPModel"
    text_dir = _snapshot(_TEXT, cache_dir)
    return _TorchEncoder(vision_dir, text_dir, cpu_threads)


def _unit_vector(values: Sequence[float]) -> _Vector:
    if len(values) != _DIMENSIONS or any(not math.isfinite(value) for value in values):
        raise ClipUnavailable(f"Expected a finite {_DIMENSIONS}-dimension embedding")
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ClipUnavailable("Embedding has a zero or non-finite norm")
    return tuple(value / norm for value in values)


class ClipAnalyzer:
    """Use one lazy encoder pair and bounded in-memory embedding caches per worker."""

    def __init__(self, cache_dir: Path | None = None, *, cpu_threads: int = 2, cache_entries: int = 64) -> None:
        if cpu_threads < 1 or cache_entries < 0:
            raise ValueError("cpu_threads must be positive and cache_entries nonnegative")
        self._cache_dir, self._threads, self._capacity = cache_dir, cpu_threads, cache_entries
        self._encoder: _Encoder | None = None
        self._images: OrderedDict[str, _Vector] = OrderedDict()
        # Do not retain candidate text in the cache; key by exact preprocessed UTF-8 bytes.
        self._texts: OrderedDict[str, tuple[_Vector, int]] = OrderedDict()
        self._lock = Lock()

    def _cached(self, cache: OrderedDict[str, _Cached], key: str, compute: Callable[[], _Cached]) -> tuple[_Cached, bool]:
        if key in cache:
            cache.move_to_end(key)
            return cache[key], True
        value = compute()
        if self._capacity:
            cache[key] = value
            if len(cache) > self._capacity:
                cache.popitem(last=False)
        return value, False

    def score(self, image_bytes: bytes, candidates: Sequence[str]) -> ClipReport:
        """Score one validated source image against ordered, independent descriptions."""
        started = perf_counter()
        if isinstance(candidates, str) or not 1 <= len(candidates) <= _MAX_CANDIDATES:
            raise ClipInputError(f"Supply between 1 and {_MAX_CANDIDATES} candidate descriptions")
        texts = []
        for index, value in enumerate(candidates):
            if not isinstance(value, str) or len(value) > _MAX_TEXT_CHARS:
                raise ClipInputError(f"Candidate {index} must be a string of at most {_MAX_TEXT_CHARS} characters")
            prepared = prepare_clip_text(value)
            if not prepared:
                raise ClipInputError(f"Candidate {index} is empty")
            texts.append(prepared)
        with self._lock:
            tick = perf_counter()
            image_hash = sha256(image_bytes).hexdigest()
            in_cache = image_hash in self._images
            if not in_cache:
                _, image = load_image(image_bytes)
            image_ms = (perf_counter() - tick) * 1000
            load_ms = 0.0
            if self._encoder is None:
                tick = perf_counter()
                self._encoder = _load_encoder(self._cache_dir, self._threads)
                load_ms = (perf_counter() - tick) * 1000
            encoder = self._encoder
            tick = perf_counter()
            if in_cache:
                self._images.move_to_end(image_hash)
                image_vector = self._images[image_hash]
            else:
                image_vector, _ = self._cached(self._images, image_hash, lambda: _unit_vector(encoder.image(image)))
            image_ms += (perf_counter() - tick) * 1000
            scores = []
            for index, text in enumerate(texts):
                tick = perf_counter()
                key = sha256(text.encode("utf-8")).hexdigest()

                def encode_text() -> tuple[_Vector, int]:
                    vector, tokens = encoder.text(text)
                    return _unit_vector(vector), tokens

                try:
                    (text_vector, count), hit = self._cached(self._texts, key, encode_text)
                except ClipInputError as exc:
                    raise ClipInputError(f"Candidate {index}: {exc}") from exc
                similarity = math.fsum(a * b for a, b in zip(image_vector, text_vector, strict=True))
                scores.append(ClipScore(
                    index, min(1.0, max(-1.0, similarity)), count, hit, (perf_counter() - tick) * 1000, key,
                ))
            return ClipReport(
                *CLIP_IDENTITY, image_hash,
                tuple(scores), load_ms, image_ms, in_cache, (perf_counter() - started) * 1000,
            )
