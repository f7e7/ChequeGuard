# ChequeGuard — Stage 4 Docker environment

Stage 5 follow-up: the [application skeleton](project_skeleton.md) now uses the same
dependency lock/base with a packaged entry point, configuration/logging and SQLite.
See the [current README](../README.md) for run/test commands and `stage5-*` tags.
This report preserves the measured Stage 4 environment and its Paddle limitation.

2026-12-01 · Linux amd64 · CPU only. This is an environment setup, not an
implementation of document analysis. Start with [installation](installation.md).

## Implemented scope

The digest-pinned official base provides **CPython 3.11.18**:
`python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1`.
The default image has no CUDA packages and requires no GPU. Dependency resolution,
installation and native probes run in Docker, not host Python.

`requirements.in` records direct requirements; `requirements.txt` locks all **58**
resolved runtime distributions and the exact selected wheel SHA256 values. Torch
2.10.0+cpu and torchvision 0.25.0+cpu use explicit official CPU-wheel URLs so PyPI
cannot substitute a CUDA build. Binary-only installation refuses source builds.
Transformers 4.57.6, sentence-transformers 5.2.0, NumPy 2.2.6, Pandas 2.3.3,
Pillow 12.1.0, Streamlit 1.52.2, SciPy 1.15.3, scikit-learn 1.6.1 and PyArrow
20.0.0 retain the Stage 1 candidates. CLIP/BLIP classes are imported without loading
pretrained weights. OpenCLIP is omitted because Transformers is the selected loader.

Only `libgomp1` is added through apt. Headless OpenCV 4.11.0.86 removes the need
for contrib/OpenGL/desktop libraries once the incompatible Paddle graph is omitted.
No compiler, curl, Git executable or CUDA toolkit is installed. OS package versions
are recorded at `/opt/chequeguard/os-packages.txt`. The Python base and wheel graph
are pinned; apt uses current Bookworm repositories for OS patches. Thus this setup
is repeatable at the Python-artifact level, not a claim of bit-identical OS layers
forever. A Debian repository snapshot would be needed for that stronger property.

## Native compatibility findings

The actual CPU is the i5-2400S, four cores, AVX present and AVX2/FMA/F16C absent.
Native tests run in isolated child processes and with outbound networking removed
for the final offline check. Docker exposes the real CPU; it does not emulate AVX2.

- PyTorch CPU: matmul, convolution, layer normalization and scaled-dot-product
  attention passed. Its reported CPU capability is `DEFAULT`; CUDA is unavailable.
  NNPACK reports unsupported hardware and falls back; this is a performance warning,
  not a failed test or a reason to install CUDA.
- torchvision: compiled NMS and image-to-tensor transformation passed.
- NumPy: matrix product and linear solve passed. OpenCV: resize, colour conversion,
  threshold and contours are tested. Pillow: PNG encode/decode is tested.
- Pandas/PyArrow: Persian string and integer round-trip is tested. SciPy/scikit-learn
  native operations and hub/tokenizer/safetensors imports/serialization are tested.
- SQLite: Persian/integer round-trip and WAL on the persisted database directory
  are tested. The diagnostic uses temporary test tables/files, not an application DB.
- Streamlit import and the live HTTP health endpoint are checked independently.

**Paddle is an unresolved compatibility issue, not an installed capability.**
In a disposable container using this CPU/base, PaddlePaddle **3.3.0** and the
documented older candidate **3.0.0** both terminated during `import paddle` with
SIGILL (child return code **-4**, shell status **132**). The same failure occurred
with `FLAGS_use_mkldnn=0`. The exact offending CPU instruction/library was not
identified; do not claim a proven AVX2 requirement from SIGILL alone. PaddleOCR
3.3.2 and PaddleX 3.3.11 imports could pass because they do not prove engine execution.
Their import success is insufficient to override the failed Paddle runtime.

Consequently **PaddlePaddle, PaddleOCR, PaddleX and their unused OCR-only dependencies
are excluded from the final lock/image**. No alternative OCR engine is silently
substituted. `OCR_MODE=unavailable` is explicit. No PP-OCRv5 model or Persian crop
inference was run. Installing older Paddle wheels or disabling oneDNN is not a
verified workaround. A compatible upstream binary or carefully justified separate
runtime/export investigation would require another reviewed task. Published Paddle
AVX/Python prerequisites had not guaranteed this exact wheel would execute here.
See [official Paddle prerequisites](https://raw.githubusercontent.com/PaddlePaddle/docs/develop/docs/install/pip/linux-pip_en.md).

The earlier reports remain dated research/design snapshots. This document and the
actual lock supersede their tentative installation candidates, especially Paddle and
the previously proposed contrib OpenCV pin. Pretrained CLIP/BLIP/Persian OCR accuracy,
model inference memory/latency and Windows native execution remain unverified.

## Files and container behaviour

- `Dockerfile`: pinned Python, minimal OS runtime, hash-checked dependency stage,
  nonroot runtime and a `validation` target adding only standard-library unit tests.
- `docker-compose.yml`: one `app` service, Linux amd64, loopback-only port 8501,
  CPU/memory/PID caps, init process and bounded `on-failure:3` restart policy.
- `scripts/container_entrypoint.py`: validates thread configuration, applies BLAS
  thread limits before imports and execs either diagnostics/tooling or Streamlit.
- `scripts/environment_ui.py`: a small environment landing page only; no upload,
  inference, comparison or model-download feature.
- `scripts/check_environment.py`: isolated native/primitive checks; JSON report and
  nonzero exit on failure. SIGILL/timeouts are reported, not masked. `--health`
  only uses standard-library HTTP and never imports ML packages or loads models.
- `.dockerignore`: allowlists build inputs; Git history, secrets, datasets, model
  weights, host caches and output artifacts never enter the build context.

Health is **liveness**, not model readiness. The environment page can be healthy
with OCR unavailable and model cache empty. Docker does not automatically restart
an unhealthy-but-running process. Bounded restart handles process failures without
an endless native-crash loop. Full application readiness/classification belongs to
a later stage, following [architecture](architecture.md).

## Persistence and resource controls

| Storage | Container path | Mode |
| --- | --- | --- |
| Named `model-cache` volume | `/var/lib/chequeguard/models` | Persistent; model weights belong here later |
| Named `runtime-cache` volume | `/var/cache/chequeguard` | Persistent library/cache artifacts |
| Named `sqlite-data` volume | `/var/lib/chequeguard/db` | Persistent DB directory including WAL/SHM |
| Host `DATASET_DIR`, default `./datasets` | `/data/datasets` | Read-only, outside image |
| Named `analysis-outputs` volume | `/data/outputs` | Persistent diagnostics and future outputs |

Named volume directory ownership is initialized in the image for **UID/GID 10001**.
No host directory is recursively chowned. Outputs use a named volume rather than
the Stage 3 proposed bind mount to avoid cross-platform write-permission problems;
export explicitly with `docker compose cp`. Dataset mount is deliberately read-only
and must exist before Compose starts. Keep the stable Compose project name
`chequeguard` or use the same explicit project name every time to find the same data.

`CPU_THREADS=2` applies OMP/MKL/OpenBLAS/NumExpr and the diagnostic's torch intra-op
threads; torch inter-op and OpenCV are set to one in their checks. `APP_CPU_LIMIT=3.0`
is a cgroup CPU-time quota, not CPU affinity or thread count. `APP_MEM_LIMIT=12g`
caps RAM; the same swap limit requests no extra container swap when supported.
Check actual enforcement on each host. These initial limits are allowances, not
measured pretrained-inference requirements. WSL must have enough VM allocation
above the container limit and adequate virtual-disk capacity.

`APP_PORT`, `CPU_THREADS`, `APP_CPU_LIMIT`, `APP_MEM_LIMIT`, `DATASET_DIR` are the
supported `.env` knobs. `.env` is used for Compose substitution; it is not blindly
injected. Compose explicitly forwards selected settings. Offline/CPU/OCR-unavailable
mode is fixed in the current service. See [Compose environment precedence](https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence).

## Build, inspect and check

From the repository root in Debian Bash or a WSL2 Linux shell:

```bash
cp -n .env.example .env
mkdir -p datasets
docker compose config --quiet
docker compose build app
docker compose run --rm app check --output /data/outputs/environment_validation.json
docker compose run --rm app python -m pip check
docker compose up -d app
docker compose ps
docker compose exec app python scripts/check_environment.py --health
```

Visit [local environment page](http://localhost:8501). Full diagnostics print package
versions, CPU capabilities and check outcomes; the persisted JSON explicitly says
pretrained inference is unverified and Paddle is not installed. No checkpoint is
loaded or fetched. The health endpoint follows [Streamlit's Docker guidance](https://docs.streamlit.io/deploy/tutorials/docker).

To prove the environment checks work without internet, use a temporary container
with **no network** (this mode is for the check, not for the published UI):

```bash
docker run --rm --network none chequeguard:stage4-cpu check --skip-storage
```

`--skip-storage` is only for this image-only check without Compose mounts. Normal
Compose diagnostics must include storage tests. HF offline settings and no model
constructors prevent downloads here; they are not a blanket network firewall for a
future Paddle downloader. No model-acquisition command is implemented in Stage 4.

Run the diagnostic failure-handling tests entirely in Docker:

```bash
docker build --target validation -t chequeguard:stage4-validation .
docker run --rm --network none chequeguard:stage4-validation python -m unittest discover -s tests -v
```

Inspect/export without editing live volume contents:

```bash
docker compose logs --tail=100 app
docker compose exec app id
docker compose exec app python -c "import torch; print(torch.__version__, torch.version.cuda)"
mkdir -p outputs
docker compose cp app:/data/outputs/environment_validation.json ./outputs/environment_validation.json
docker compose stop
```

`docker compose down` removes the container/network but keeps named volumes.
**Do not add `-v`** to routine shutdown. The SQLite backup API/quiesced backup is
required once actual DB data exists; do not copy only a live WAL database file.

## Refreshing the dependency lock

Changing a dependency is a reviewed task, not a startup action. Update
`requirements.in`, then resolve in the exact base image. This command uses only a
temporary container and a project-local ignored metadata directory; no host pip.

```bash
mkdir -p .cache/lock
docker run --rm --platform linux/amd64 --mount type=bind,source="$PWD",target=/work -w /work python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 python -m pip install --dry-run --ignore-installed --only-binary=:all: --report /work/.cache/lock/report.json -r requirements.in
docker run --rm --network none --mount type=bind,source="$PWD",target=/work -w /work python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 python scripts/lock_requirements.py .cache/lock/report.json requirements.txt
```

Run these commands from Debian/WSL Bash; a first base pull is a container-image
download, not a model download. Regenerate and review all wheel hashes/provenance,
rebuild, repeat native offline/storage/health tests, and commit/push the reviewed
changes under `AGENTS.md`. Dry-run reports may cause wheel/metadata transfers and
only establish resolution; they do not certify CPU execution. The lock generator
rejects CUDA packages, Paddle packages, untrusted CPU-wheel hosts and credentialed
URLs. Pip tool/bootstrap versions are inherited from the pinned base; no implicit
pip upgrade occurs.

## Validation record

The local final-image results, image size and remaining limits are recorded below
after the Stage 4 build checks. No Windows host is accessible from this task, so
Windows instructions are a portability procedure, not a claim of a Windows test.

Measured on the Debian i5-2400S in this task:

- Runtime image built successfully: `chequeguard:stage4-cpu`, image ID
  `sha256:99e5a85eda8a6609606b75127a344c26a5447c40d9e1e3d0a7151a344d78fe0b`.
- Unpacked Docker image size: **1,635,348,241 bytes (~1.52 GiB)**. This excludes
  datasets, persistent volumes and Docker build cache; compressed transfer size differs.
- CPython **3.11.18**, Linux amd64, nonroot **10001:10001**, CPU capability
  `DEFAULT`, CUDA unavailable, two torch intra-op threads and one inter-op thread.
- **13/13** Compose core/runtime/storage checks passed, including SQLite WAL and
  temporary writes in all four writable named-volume roots. SQLite runtime: **3.40.1**.
- **12/12** image-only native checks passed again with `--network none`; storage was
  intentionally skipped only for this unmounted offline test.
- **6/6** standard-library unit tests passed in the Docker validation target,
  including SIGILL, timeout, missing-result and invalid-thread handling.
- `pip check` passed in the build and final running service. No CUDA distributions
  or Paddle/PaddleOCR/PaddleX are installed. Final running scripts and requirement
  hash were compared against the checkout and matched.
- Requirement-lock SHA256:
  `f2facbd1d36460fb8cef312e9a8756e403f06f94926faa4bc00521eaf249876d`.
- Docker reported/enforced configuration: 3.0 CPU quota, 12 GiB memory cap,
  no extra configured swap allowance, five mounts and read-only dataset mount.
  The service became **healthy**, and the local HTTP health endpoint returned 200.
- All four writable named-volume test markers and the saved diagnostic report
  survived forced container recreation; test markers were then removed. The model
  volume held no checkpoint files, only a small native Xet diagnostic log produced
  by its import. No model weights were acquired or copied into the image.
- Disposable compatibility-probe container and its task-only pip cache volume were
  removed. The actual application model/cache/SQLite/output volumes remain intact.
  No existing unrelated Docker artifacts or system Python packages were changed.

Unresolved: compatible Persian OCR runtime, real pretrained CLIP/BLIP inference and
accuracy/latency/RAM evaluation, and verification on an actual Windows/WSL2 computer.
Core environment success does not claim that these capabilities work.
