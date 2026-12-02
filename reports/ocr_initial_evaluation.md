# Stage 8: initial Persian OCR evaluation

**Status on December 2, 2026: native runtime blocked.** No real OCR predictions
were collected. CER, WER, recognition latency, and model-backed memory usage
are unavailable for both printed and handwritten Persian. No model checkpoints
were downloaded. The default image still excludes Paddle.

## Measured compatibility

Host: Debian 13 (trixie), Intel Core i5-2400S (four cores), `avx` present,
`avx2`, `fma` and `f16c` absent. Docker Engine 26.1.5+dfsg1 ran the test as
Linux amd64 with CPython 3.11.18 in the pinned Debian Bookworm based image.

The wheel under test was `paddlepaddle-3.3.0-cp311-cp311-manylinux1_x86_64.whl`.
It installed into a temporary directory in a disposable, network-disabled
container. The child process attempted `import paddle`, `set_device('cpu')`
and a one-element tensor operation. Both with the default environment and
with `FLAGS_use_mkldnn=0`, the process stopped at `import paddle`. Python's
`subprocess` returned **−4 (SIGILL)**; the corresponding shell convention is
132. The exact diagnostic starts with:

```text
Fatal Python error: Illegal instruction
```

`faulthandler` shows native module creation at `paddle/base/core.py`, line 267.
The tensor operation was never reached. This demonstrates that this wheel
cannot initialize on the target and that this oneDNN flag does not resolve it.
It does not identify the faulting instruction or establish a universal ISA
requirement. The [Stage 4 probe](../docs/docker_setup.md) also recorded a failed
PaddlePaddle 3.0.0 import and successful wrapper-only imports, which did not
qualify the engine. WSL2 and other CPU models were not tested.

To reproduce the Stage 8 result with the already acquired wheels mounted at
`/wheels`, run the following in the validation image under `--network none`
(see the [Docker commands](../docs/ocr_integration.md)):

```bash
python -m pip install --no-deps --no-index --find-links /wheels \
  --target /tmp/paddle-deps paddlepaddle==3.3.0 opt-einsum==3.3.0 \
  httpx==0.28.1 httpcore==1.0.9 anyio==4.12.1 h11==0.16.0
PYTHONPATH="/tmp/paddle-deps:$PYTHONPATH" python -m chequeguard.ocr
```

## Docker validation

All 56 tests passed in the network-disabled Docker validation image with the
synthetic dataset mounted read-only (7.118 seconds for the test suite). This
includes nine OCR tests. The checked-in probe returned `sigill`, wheel version
`3.3.0`, and child return code `-4` when the disposable wheel was present. The
same probe reports `missing` in the default dependency environment.

## Evaluation when a backend qualifies

The synthetic corpus has 500 image–registration pairs but only 175 unique
images. Use unique image hashes and image-side `image_transcription`, never
the potentially altered registration, as the OCR reference. Reserve the
29 unique test images from eight source families for the held-out report.
The generated images use print rendering. Blur, rotation, and low resolution
are not proxies for connected handwriting; handwriting needs a separate
transcribed benchmark. See the [dataset statistics](../docs/dataset_statistics.md).

The manifest does not transcribe every label/header or provide field polygons.
Audit field coordinates against the generator before scoring and keep a
versioned alignment record. Report an aligned field-crop recognition score
separately from full-image detection plus recognition using independently
verified field locations. Count a missed readable field as an empty
prediction. Report the number of unscored absent/occluded references and
report unexpected detections separately. Include reference counts and edits
for literal Unicode CER (including spaces) and WER (whitespace-delimited),
with no digit or Arabic/Persian folding. Break results out by difficulty,
low resolution, digit script and letter style where coverage permits.

Record cold worker startup, warm document median and p95 latency, batch size,
variant, CPU threads, model revisions and precision, and worker peak RSS on
the target. The integration tests exercise timings and mixed-script strings
with simulated predictions on a downscaled real synthetic fixture. Those
checks establish data preservation and coordinate mapping only. Calibration,
printed accuracy and handwriting performance remain unmeasured.
