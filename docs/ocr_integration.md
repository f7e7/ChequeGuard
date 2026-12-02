# Stage 8: Persian OCR integration

The selected PaddlePaddle CPU wheel cannot initialize on the target Debian
machine. The optional OCR adapter is implemented and its contract is tested
with simulated predictor results. Default Docker builds keep Paddle packages
out of the application, and there is no OCR wiring in Streamlit or SQLite.
See the [initial evaluation](../reports/ocr_initial_evaluation.md) for the
measured runtime failure and the outstanding accuracy checks.

## Selected stack

The baseline remains PaddleOCR 3.3.2 and PaddleX 3.3.11 over the PaddlePaddle
3.3.0 CPU wheel, with `PP-OCRv5_mobile_det` and
`arabic_PP-OCRv5_mobile_rec`. The upstream [PaddleOCR language mapping](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html)
assigns Persian (`fa`) to the Arabic-script model. The adapter specifies the
recognizer directly, which implements that selection without language auto-detection.
Upstream Persian support identifies the intended model; it does not establish
accuracy on cheque text, mixed digits, or handwriting. See the [detector](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det)
and [recognizer](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec) cards.

## Runtime and data contract

- `python -m chequeguard.ocr` checks the pinned wheel in a child process with
  oneDNN disabled, CUDA unused, and a time limit. JSON reports `ready`, `missing`,
  `version_mismatch`, `sigill`, `timeout`, or `failed`. The exit code is 0 for
  `ready` and 1 otherwise. Passing the import and CPU tensor operation would
  still leave real model inference to verify.
- `PaddleOCRWorker.from_local_models(root, cpu_threads=2)` checks the runtime
  before it opens any checkpoint. It expects two named directories beneath
  `root` with `inference.json`, `inference.yml`, and `inference.pdiparams`, and
  passes those paths explicitly. A missing file fails closed. For a future
  qualified worker, pin the model revisions and record hashes before use.
- Run a dedicated serial worker in a network-disabled Linux container. Set
  `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=1` before startup to skip the pinned
  PaddleX version’s host connectivity check. Keep one OpenCV distribution.
  The PaddleX dependency graph expects `opencv-contrib-python==4.10.0.84`; installing it alongside headless OpenCV
  would let both wheels own the `cv2` namespace. The default dependency lock
  and Docker image remain unchanged. The subprocess probe isolates an import
  crash; a future model load or inference crash is isolated by the worker
  container, not by the Python class.
- Reuse one detector and one recognizer per worker. The adapter processes
  one image and one text crop at a time (batch size 1) with CPU threads
  configurable and oneDNN and high-performance inference disabled. It uses
  the [cropper from pinned PaddleX](https://github.com/PaddlePaddle/PaddleX/blob/v3.3.11/paddlex/inference/pipelines/ocr/pipeline.py),
  converts the selected preprocessing variant to BGR, and maps the detector
  quadrilateral back to the original encoded pixel coordinates. Close the
  worker when finished. Do not share it across concurrent callers.
- Each detected region yields its index, original text, confidence,
  quadrilaterals, original bounding rectangle, and recognition-call time.
  The document yields the input hash, variant, model names, detector time,
  total warm-call time, and Linux process peak RSS in KiB. RSS is a lifetime
  peak for the worker process. There is no recognition confidence cutoff or
  normalization in this layer. Paddle's native JSON projections are kept
  for the detector and each recognition result; the projections omit pixel
  data. Indices preserve detector order without asserting Persian page
  reading order. An empty detection is valid; a runtime failure is separate.

## Reproduction on Debian or in WSL2 Bash

Generate the local fixture first if needed using the [dataset commands](dataset_design.md).
Then run the model-free checks:

```bash
docker build --target dataset-tools -t chequeguard:stage8-validation .
docker run --rm --network none \
  -e CHEQUEGUARD_TEST_DATASET=/data/datasets/generated \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  --entrypoint python chequeguard:stage8-validation -m unittest discover -s tests -v
docker run --rm --network none --entrypoint python \
  chequeguard:stage8-validation -m chequeguard.ocr
```

The last command is expected to report `missing` and exit 1 in the default
image. The native-wheel check in the evaluation report uses a disposable
Docker installation and no model weights.

## Options requiring review

1. Evaluate [RapidOCR with ONNX Runtime](https://rapidai.github.io/RapidOCRDocs/main/model_list/).
   Upstream lists PP-OCRv5 mobile detection and the Arabic mobile recognizer
   for this backend. This is the closest candidate to the selected model
   family. Wheel compatibility on the i5, export provenance, character
   dictionary, decoding, and accuracy need separate verification. No
   equivalence to the selected Paddle checkpoint is claimed.
2. A conservative CPU build of Paddle could retain the baseline checkpoint
   format. This carries a build and maintenance cost, with no demonstrated
   fix or reproducible supported configuration for this machine.
3. [Tesseract `fas` data](https://github.com/tesseract-ocr/tessdata_fast/blob/main/fas.traineddata)
   is a candidate printed Persian baseline. It changes the OCR method and
   requires its own accuracy and compatibility tests.

No substitute was installed or selected.
