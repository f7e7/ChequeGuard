# ChequeGuard technical documentation

This describes the Stage 15 runtime and links back to the separately versioned
research experiment. The [academic report](final_academic_report.md) interprets
the results; the [user manual](user_manual.md) describes the interface.

## Runtime and source map

- `src/chequeguard/__main__.py`, `config/` and `core/startup.py` implement CLI entry, settings, readiness and database initialization.
- `preprocessing/` validates the decoded format and bounds, normalizes image orientation, and produces non-destructive variants. `core/analysis.py` creates previews and coordinates one analysis at a time; model inputs retain the original encoded bytes.
- `ocr/` defines the Paddle adapter and isolated native runtime probe. On the qualified Debian configuration, `OCR_MODE=unavailable`. Do not add a wheel to the runtime lock based on wrapper import alone.
- `core/normalization.py` and `extraction/` implement typed Persian parsing and optional deterministic image-field extraction from supplied OCR regions. They never fill missing region evidence from the submitted text.
- `multimodal/` contains lazy CLIP and BLIP backends and checkpoint integrity checks. `core/model_worker.py` runs one local model per invocation; the service launches workers sequentially, with per-stage timeouts and a private input pipe. Model failure produces missing/failed stage evidence.
- `decision/` validates input binding, evaluates structured comparisons, preserves reasons and applies evidence gates. An unsupported OCR observation or unbound score cannot confirm a match. See the [decision contract](decision_rules.md).
- `storage/` and `ui/` implement versioned SQLite history and the Persian RTL interface. The v2 database stores completed evidence snapshots. It does not store raw uploads or their filenames.

## Building and operating

The project uses the pinned Python 3.11 Bookworm base in `Dockerfile`,
CPU wheels and a hash-checked `requirements.txt`. The current lock uses
Transformers 5.10.2, sentence-transformers 5.6.0 and CPU PyTorch 2.10.0.
The `runtime` target serves the app; `validation` includes tests;
`dataset-tools` adds the Persian dataset rendering font stack.

```bash
mkdir -p datasets
docker compose config --quiet
docker compose up --build -d app
docker compose exec app python -m chequeguard status
```

By default the port is 8501 on host loopback, the app is non-root, and CPU
threads, quota and memory are configurable from the [environment example](../.env.example).
The dataset bind and model cache are read-only for inference; the runtime
cache, SQLite and output volumes are separate and persistent. Model acquisition
is an explicit network step ([CLIP](clip_integration.md),
[BLIP](blip_integration.md)); do not make a prepared production volume writable
or acquire models while serving from that same volume. No checkpoint is
downloaded at startup. Offline model settings do not constitute a network
firewall. See the [security review](../reports/security_review.md), particularly
the networking caveat for the tested Docker Engine.

`python -m chequeguard health` checks Streamlit HTTP liveness.
`python -m chequeguard status` checks application infrastructure and does
not certify OCR or model availability. `python -m chequeguard.ocr` reports
`missing` in the default image and exits with status 1. For a cold-start and
persistence smoke test, follow the [final QA guide](../reports/final_qa_report.md).
Stop using `docker compose stop`; do not delete the named database volume
during routine maintenance. History is shared within the instance and is
neither authenticated nor encrypted by the app. Use synthetic data only.

## Reproduction and compatibility

- Historical comparisons: use the [Stage 13 protocol](evaluation_methodology.md), seed 20261202 and the Stage 13 source/lock at commit `be71db5` in a separate clean checkout. Preserve family splits and compare the manifest hash to [the archived result](../reports/evaluation_results.json). Retain reference transcripts as a clearly named diagnostic input only; do not enable its thresholds in the app.
- Current partial runtime: use the [Stage 15 test and profile commands](../reports/final_qa_report.md) and [CPU profile](../reports/performance_report.md). Dependency upgrades make timing and model behavior across releases non-interchangeable. Do not add model-only research timings to estimate the full pipeline.
- The [installation instructions](installation.md) also describe Docker Desktop/WSL2. Those steps describe an intended Linux-container workflow. Windows operation has not been validated; the verified target is Debian amd64.
