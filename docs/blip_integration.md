# Stage 11: Offline BLIP Base image captioning

`BlipCaptioner.caption(image_bytes)` generates a short image-only description
with the published [Salesforce BLIP Base captioning checkpoint](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/82a37760796d32b1411fe092ab5d4e227313294b).
The pinned revision is `82a37760796d32b1411fe092ab5d4e227313294b`. It uses
`BlipForConditionalGeneration` and the checkpoint's image processor. This is
a caption generator; it does not score a supplied text–image pair or produce
an Image-Text Matching score. Its model card describes English captioning.
The implementation performs no translation and makes no Persian OCR claim.

## Worker and evidence

```python
from chequeguard.multimodal.blip_captioner import BlipCaptioner, check_blip_availability

availability = check_blip_availability()  # local files only, no model initialization
captioner = BlipCaptioner(cpu_threads=2, max_new_tokens=16)
report = captioner.caption(image_bytes)
print(report.caption, report.inference_ms, report.hit_token_limit)
```

Keep one captioner per serial CPU worker. It initializes its FP32 model on
the first valid cache miss, with no gradients. Stage 7 image intake validates
the encoded bytes, applies EXIF orientation, and produces RGB. The published
processor then resizes to 384 × 384 and normalizes. There is no OCR-derived
crop, submitted text, prompt, or expected document label given to BLIP.
Generation uses one image, one beam, no sampling, and a per-generation decoder
cache. The default budget is **16 new tokens**, with a supported range of 1–32
via the constructor or individual call. Reported token counts exclude the
start token and include the stop token when present. `hit_token_limit` marks
outputs that reach the budget without that stop token.

`CaptionReport` carries the image SHA-256, model ID and revision, generated
caption, generation metadata, and timings for model load, preprocessing,
inference, and total elapsed time. The worker keeps at most 32 captions in
memory by default (keyed by image digest and generation budget within the
pinned worker). A hit avoids preprocessing and inference. Set
`cache_entries=0` to disable reuse. The checkpoint persists separately in
the Docker model volume; the caption cache does not survive worker exit.

`check_blip_availability()` checks the pinned local files and weight size.
A cached response certifies file presence only. The cold loader verifies the
weight digest before loading; an absent, incomplete, corrupt or incompatible
checkpoint raises `BlipUnavailable`. Invalid images keep the Stage 7
`ImageValidationError`; processor errors, generation failures and empty
captions raise `BlipInferenceError`. The caller should report unavailable
evidence in those cases. There are no automatic downloads, model swaps,
cloud calls, or retries in inference.

Treat every caption as generated supplementary evidence. It may describe
coarse visual context, omit the document category or hallucinate a scene.
Do not extract amounts, dates, names, bank names or account identifiers from
it. It cannot fill an absent OCR field, override an exact mismatch, or decide
the final classification. See the [initial evaluation](../reports/blip_initial_evaluation.md)
for the observed failure modes. The captioner is not yet wired into the UI,
persistence, or decision engine.

## Docker acquisition and verification

Use the existing model volume, substituting the name from your Compose project
if needed. Acquisition is an explicit step. This pinned Salesforce release
publishes a PyTorch `.bin` rather than safetensors. The implementation uses
only that official checkpoint and explicitly uses PyTorch's restricted
weights-only loader. The read-only inference cache is resolved locally, and
weights, configuration, and tokenizer files are checked against pinned
SHA-256 digests at cold load. Extra snapshot entries are rejected.

```bash
docker build --target dataset-tools -t chequeguard:stage11-validation .
docker run --rm -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
  -e HF_HUB_DOWNLOAD_TIMEOUT=40 \
  -v chequeguard_model-cache:/var/lib/chequeguard/models \
  --entrypoint python chequeguard:stage11-validation \
  -c 'from chequeguard.multimodal.blip_captioner import acquire_blip_model; print(acquire_blip_model())'
```

Run the test and evaluation with networking off. Omit the model opt-in flags
and the model mount for model-free testing. If necessary, first generate the
[Stage 6 dataset](dataset_design.md).

```bash
docker run --rm --network none --cpus=2 --memory=4g \
  -e CHEQUEGUARD_TEST_BLIP=1 -e CHEQUEGUARD_TEST_CLIP=1 \
  -e CHEQUEGUARD_TEST_DATASET=/data/datasets/generated \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
  --entrypoint python chequeguard:stage11-validation -m unittest discover -s tests

docker run --rm --network none --cpus=2 --memory=4g \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
  --entrypoint python chequeguard:stage11-validation \
  scripts/evaluate_blip.py /data/datasets/generated
```
