# Stage 10: Local multilingual CLIP similarity

`ClipAnalyzer.score(image_bytes, candidates)` produces cosine scores for
independent descriptions of one document. Use the same analyzer for serial
work in one CPU worker. It loads the checkpoint pair on the first valid
request, keeps one vision tower and one text tower, and runs in evaluation
mode and FP32 without gradients. The app does not call it from Streamlit yet.

## Checkpoints and compatibility

This profile uses the projected image tower from
[`sentence-transformers/clip-ViT-B-32`](https://huggingface.co/sentence-transformers/clip-ViT-B-32/tree/327ab6726d33c0e22f920c83f2ff9e4bd38ca37f)
(`327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`). This is the image counterpart
named by the [`clip-ViT-B-32-multilingual-v1` model card](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/blob/58edf8cada9e398793dca955574a48cbb7f18be2/README.md).
The multilingual text checkpoint is pinned at
`58edf8cada9e398793dca955574a48cbb7f18be2`. It maps multilingual DistilBERT
representations through mean pooling and a learned dense projection into the
selected CLIP space. The code uses the complete Sentence Transformers text
pipeline, including the separate projection weights. The vision artifact
bundles the original English text weights, but the analyzer instantiates
only the projected vision tower. No alternate CLIP, unrelated 512-dimensional
encoder, or English baseline is enabled by this profile. Compatibility rests
on the published training pairing and pinned checkpoints, not dimensionality.

Image bytes pass through Stage 7's validated intake and EXIF correction.
The checkpoint processor converts the RGB image to the model's 224-pixel
input with its own normalization and resize/center-crop settings. For wide
cheques the center crop can omit printed material near the edges. This
profile does not apply the OCR enhancement variants or stretch documents to a
square. Text is trimmed and NFC-normalized in logical Unicode order, then
processed by the published tokenizer. The 128-token limit includes special
tokens. Overlength candidates raise an indexed `ClipInputError`; an analysis
must supply shorter independent descriptions explicitly. No silent truncation
or automatic chunk pooling is applied.

The report identifies the checkpoint revisions, channel, source image hash,
and ordered candidate scores with token counts and the SHA-256 of each
prepared description. [Evidence fusion](decision_engine.md) uses that digest
to select the submitted text’s score rather than a control score. The report includes cold model-load
latency, image preparation/encoding latency, and per-candidate lookup or
encoding and scoring latency. The worker L2-normalizes finite, nonzero image
and text embeddings, then computes their dot product. The analyzer uses two
separate bounded in-memory LRU caches (64 entries each by default) for image
and text embeddings. Keys are hashes of image bytes and prepared text. These
caches are scoped to one pinned analyzer and disappear on worker exit; no raw
candidate strings enter the cache. Use `cache_entries=0` to disable reuse.

A cosine score is **not a calibrated probability or exact field check**.
A score must not validate an amount, date, recipient, or bank name, and this
API assigns no consistency label or acceptance threshold. Use Stage 9's
structured evidence and deterministic field comparison for exact claims.

## Cache and offline Docker workflow

Build the existing validation target (Debian or WSL2 Bash), then explicitly
acquire the approved artifacts once into the existing named model volume.
Use your Compose project volume name if it differs from the default below.
The acquisition fetches only the pinned safetensors/configuration files and
verifies SHA-256 for weights, configuration, and tokenizer files. Inference
resolves the pinned revisions from the read-only local cache and verifies
every file at cold load. A snapshot with extra files is rejected; use a clean
volume and the allowlisted acquisition below rather than mounting a full clone.

```bash
docker build --target dataset-tools -t chequeguard:stage10-validation .
docker run --rm -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
  -e HF_HUB_DOWNLOAD_TIMEOUT=40 \
  -v chequeguard_model-cache:/var/lib/chequeguard/models \
  --entrypoint python chequeguard:stage10-validation \
  -c 'from chequeguard.multimodal.clip_analyzer import acquire_clip_models; print(acquire_clip_models())'
```

Run the opt-in test and evaluation with networking off. Omit
`CHEQUEGUARD_TEST_CLIP=1` and the model mount to run without model weights.
See [dataset generation](dataset_design.md) if the local dataset is missing.

```bash
docker run --rm --network none --cpus=2 --memory=4g \
  -e CHEQUEGUARD_TEST_DATASET=/data/datasets/generated -e CHEQUEGUARD_TEST_CLIP=1 \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
  --entrypoint python chequeguard:stage10-validation -m unittest discover -s tests

docker run --rm --network none --cpus=2 --memory=4g \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
  --entrypoint python chequeguard:stage10-validation \
  scripts/evaluate_clip.py /data/datasets/generated
```

See the [initial evaluation](../reports/clip_initial_evaluation.md) for the
probe, its limits, and measured distributions.
