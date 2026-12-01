# ChequeGuard — Docker design and portability contract

Implementation status: [Stage 4 Docker setup](docker_setup.md) records the current
environment-only files and actual validation. It excludes failed Paddle wheels,
uses headless OpenCV and named output/cache volumes, and uses bounded restart
retries. The application/process design below remains a Stage 3 specification.

Stage 3 · 2026-12-01 · **Specification, not implemented deployment**

Read [architecture](architecture.md), [future source layout](project_structure.md), [data flow](data_flow.md), [Stage 1 compatibility](dependency_compatibility.md) and [Stage 2 models](model_selection.md). All snippets below describe future files; none is created as a runnable project file in this stage. No package installation, image build/pull, model acquisition or container run is performed.

## 1. Target and build contract

Primary platform: Linux amd64, standard CPython 3.11, glibc-based `python:3.11-slim-bookworm` pinned to a verified patch and digest at implementation. Debian Docker Engine and Windows Docker Desktop/WSL2 run the **same Linux image and source**. Native Windows Python is irrelevant. Avoid Alpine/musl, Windows containers, unverified Windows ARM emulation and x86-64-v3 base binaries.

The default device is explicitly `cpu`, FP32. No NVIDIA runtime, GPU reservation, device mount, CUDA base image or default-PyPI CUDA torch package. The i5's AVX-only instruction set remains visible to native libraries inside Docker. GPU support is deferred, not required for baseline operation.

Use the already verified Compose 2.26.1-era feature set: ordinary service keys, bind/named volumes, `cpus`, `mem_limit`, `healthcheck` and `init`. No new Compose jobs/model-runner features, Swarm dependency or optional orchestration layer. Verify the proposed configuration with the installed Compose CLI when actual files exist.

## 2. Proposed Dockerfile specification

Use a small multi-stage Dockerfile whose stages share the same digest-pinned base and CPU architecture:

1. `runtime-base`: install only the necessary runtime shared libraries, CA certificates and a nonroot application account (fixed UID/GID 10001). Candidate libraries include `libgomp1`, `libglib2.0-0` and `libgl1` for the resolved full contrib OpenCV/native graph; verify rather than assuming this list is exhaustive. Remove apt lists in the same layer. Record OS package versions and repository snapshot if exact rebuilds are required.
2. `builder`: install pinned packaging tools from a separate build-tool lock; use the complete runtime wheel lock to construct `/opt/venv`, then build/install the local package without re-resolving its dependencies. Use binary wheels only for native packages; fail clearly if unavailable. Pin packaging tools/resolver too. No model initialization or checkpoint fetching in any build step. Do not copy build compilers/package caches into runtime.
3. `runtime`: copy `/opt/venv` and application configuration/assets from builder. Keep application source/package inside the image. Precreate writable home/model/DB/scratch directories with application ownership before named-volume initialization. Set `/opt/chequeguard` as workdir, expose 8501 and run as UID/GID 10001. `ENTRYPOINT` is exec-form `python -m chequeguard`; default `CMD` is `ui`. The planned dispatcher execs Streamlit for the UI so signals are handled. Do not declare anonymous Dockerfile `VOLUME`s; Compose owns storage definitions.
4. `dev`: derive from runtime, add the separately locked test tooling and tests without upgrading the runtime graph. Select this target only for Docker-based tests; normal Compose builds `runtime`.

The base image digest and final artifact hashes are deliberately **not fabricated** in this design. A future `PYTHON_BASE_IMAGE` value must be an actual verified digest, not a floating tag. The Dockerfile should fail on an unset base-image argument. BuildKit/cache optimization may reuse dependency layers, but is not a runtime dependency. Copy lockfiles before frequently changing application files so code rebuilds do not redownload dependencies.

Runtime defaults baked into image: `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`, UTF-8 locale, PATH pointing to the venv, persistent `HF_HOME` under the mounted model directory, offline hub mode, telemetry disabled, and CPU device. Runtime environment may tune only documented settings.

### Dependency reproducibility

Stage 1 candidates include CPU torch 2.10.0+cpu/vision 0.25.0+cpu, Transformers 4.57.6, sentence-transformers 5.2.0, BLIP through Transformers, PaddleOCR 3.3.2/PaddleX 3.3.11/Paddle 3.3.0, NumPy 2.2.6, Pandas 2.3.3, Pillow 12.1.0 and Streamlit 1.52.2. They remain **unresolved/unverified candidates**, not a guaranteed runnable lock. OpenCLIP is optional, not part of the default adapter path.

Resolve the complete Linux amd64/Python 3.11 graph after implementation approval. Pin every runtime/transitive package and wheel SHA256, with explicit official CPU torch/vision wheel URLs or equally constrained CPU-index provenance. Use pip hash checking and a post-install consistency check. Prevent later installs from replacing torch with a CUDA build. Pin build dependencies separately; no unbounded build isolation downloads.

Keep **exactly one** cv2 distribution: the selected PaddleX OCR extra requires `opencv-contrib-python==4.10.0.84`. Do not add opencv-python-headless beside it. Include NumPy ABI, SciPy/scikit-learn, PyArrow, tokenizers/safetensors, PDF-related transitive wheels and Xet transport in the actual graph audit, even if not all become exposed features. Never assume a Python-compatible wheel certifies Sandy Bridge execution.

No network-dependent tests during image build. Native imports/smoke tests run explicitly on the target machine after building; an image built on a newer CPU does not certify the old CPU. Record base-image digest, installed lock digest, platform, build-tool versions and source version for every analysis image. Re-audit maintained patch/security updates before pinning old candidates; version locking alone does not establish support.

## 3. Proposed docker-compose.yml shape

This annotated design uses one service and four persistent mounts. Application paths are Linux paths on both hosts. `.env` is a local future file created from the example. The example's base-image placeholder prevents treating it as a tested deployment.

```yaml
name: chequeguard
services:
  app:
    build:
      context: .
      target: runtime
      args:
        PYTHON_BASE_IMAGE: ${PYTHON_BASE_IMAGE:?Set a verified Python 3.11 image digest}
    image: chequeguard:${APP_IMAGE_TAG:-local}
    platform: linux/amd64
    init: true
    user: "10001:10001"
    env_file:
      - .env
    environment:
      CHEQUEGUARD_DEVICE: cpu
      HF_HOME: /var/lib/chequeguard/models/huggingface
      OMP_NUM_THREADS: ${CPU_THREADS:-2}
      MKL_NUM_THREADS: ${CPU_THREADS:-2}
      OPENBLAS_NUM_THREADS: ${CPU_THREADS:-2}
      NUMEXPR_NUM_THREADS: ${CPU_THREADS:-2}
      TOKENIZERS_PARALLELISM: "false"
      HF_HUB_DISABLE_TELEMETRY: "1"
      STREAMLIT_BROWSER_GATHER_USAGE_STATS: "false"
      STREAMLIT_SERVER_ADDRESS: 0.0.0.0
      STREAMLIT_SERVER_PORT: "8501"
      STREAMLIT_SERVER_HEADLESS: "true"
      STREAMLIT_SERVER_MAX_UPLOAD_SIZE: ${MAX_UPLOAD_MIB:-10}
    ports:
      - "127.0.0.1:${APP_PORT:-8501}:8501"
    cpus: ${APP_CPU_LIMIT:-3.0}
    mem_limit: ${APP_MEM_LIMIT:-12g}
    memswap_limit: ${APP_MEM_LIMIT:-12g}
    pids_limit: 256
    stop_grace_period: 60s
    restart: "no"
    healthcheck:
      test: ["CMD", "python", "-m", "chequeguard.healthcheck"]
      interval: 30s
      timeout: 5s
      start_period: 60s
      retries: 3
    volumes:
      - type: volume
        source: model-cache
        target: /var/lib/chequeguard/models
      - type: volume
        source: sqlite-data
        target: /var/lib/chequeguard/db
      - type: bind
        source: ${DATASET_DIR:-./datasets}
        target: /data/datasets
        read_only: true
        bind:
          create_host_path: false
      - type: bind
        source: ${OUTPUT_DIR:-./outputs}
        target: /data/outputs
        bind:
          create_host_path: false
volumes:
  model-cache:
  sqlite-data:
```

The future Dockerfile `ARG` must match `PYTHON_BASE_IMAGE`. This sample assumes planned dispatcher/default CMD and healthcheck module; they do not yet exist. Use `name: chequeguard` consistently to keep named-volume identity stable; different concurrent experiments need an explicit different project name and separate DB/model-write coordination. No fixed `container_name`, host-network mode or source bind mount.

`cpus: 3.0` reserves headroom on a four-core desktop by limiting CPU time; it does not pin three specific cores. `mem_limit` is a hard container cap. Equal `memswap_limit` disables extra container swap when supported; verify enforcement on Docker/WSL rather than treating swap as RAM. Two model threads plus single-stage admission are independent controls. Initial 12 GiB is a resource allowance, not a measured minimum. The WSL VM must have enough allocation above container needs for its own overhead. See [Docker resource settings](https://docs.docker.com/reference/compose-file/container-spec/).

Use no automatic restart initially: a repeatable SIGILL/OOM should not become a hidden crash loop. Docker health status alone does not restart unhealthy containers. `init: true` helps reap children; the supervisor still owns cancellation and shutdown. Changing a memory limit requires container recreation, not just changing an environment variable in a running process.

## 4. Proposed .env.example

The future example would contain these nonsecret defaults. Values with `<...>` are deliberately unresolved design placeholders, not actual image identifiers.

```dotenv
PYTHON_BASE_IMAGE=python:3.11-slim-bookworm@sha256:<verified-digest>
APP_IMAGE_TAG=local
APP_PORT=8501
DATASET_DIR=./datasets
OUTPUT_DIR=./outputs
APP_CPU_LIMIT=3.0
APP_MEM_LIMIT=12g
CPU_THREADS=2
TORCH_INTEROP_THREADS=1
OPENCV_THREADS=1
APP_OFFLINE=true
HF_HUB_OFFLINE=1
HF_HUB_DISABLE_XET=1
OCR_MODE=verified_only
OCR_ENABLE_MKLDNN=false
ANALYSIS_PROFILE=full
MODEL_REGISTRY=/opt/chequeguard/config/models.json
PROFILE_REGISTRY=/opt/chequeguard/config/profiles.json
MODEL_CACHE_ROOT=/var/lib/chequeguard/models
SQLITE_PATH=/var/lib/chequeguard/db/chequeguard.sqlite3
DATASET_ROOT=/data/datasets
OUTPUT_ROOT=/data/outputs
MAX_UPLOAD_MIB=10
MAX_IMAGE_PIXELS=20000000
OCR_MAX_LONG_SIDE=1600
MAX_OCR_LINES=128
BLIP_MAX_NEW_TOKENS=32
STAGE_TIMEOUT_SECONDS=900
LOG_LEVEL=INFO
```

Settings validator must reject invalid booleans, negative limits, CPU_THREADS beyond the configured operating plan, paths outside mounted roots, incompatible model/profile definitions and conflicting offline flags. Proposed 900-second per-stage timeout is generous/unmeasured; tune with local measurements. Only one active job is supported; there is no user-settable unlimited-worker option. OCR mode cannot bypass runtime verification. An uncalibrated full profile is not automatically ready for a `consistent` label.

`.env` provides Compose substitution **and**, through `env_file`, container variables. Compose `environment` overrides values from `env_file`; shell variables can override interpolation. Treat host-mount variables as Compose inputs, container-root paths as application settings. Inspect the rendered configuration after edits and avoid secrets in diagnostic dumps. See [Compose interpolation](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation) and [environment precedence](https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence).

No token is needed in the committed example. If a future acquisition source requires a token, supply it only to that explicit local acquisition invocation without placing it in the image/build arguments/repository or logs. No credential requirement is invented for the presently selected public models.

## 5. Proposed .dockerignore contract

Exclude `.git`, `.env` and private env variants (retain only `.env.example` if copied for documentation), host datasets/outputs, Python environments, bytecode, pytest/lint caches, model-hub/Paddle caches, downloaded weight formats, SQLite databases/WAL/SHM, upload scratch and editor files. Do not exclude packaged configs, UI fonts/license notices, source, lockfiles or unit fixtures needed by the dev stage.

Illustrative patterns for the future file:

```text
.git/
.env
.env.*
!.env.example
datasets/
outputs/
.venv/
venv/
**/__pycache__/
.pytest_cache/
.cache/
model-cache/
**/*.sqlite*
**/*.db
**/*.db-wal
**/*.db-shm
**/*.safetensors
**/*.pdiparams
**/pytorch_model.bin
```

Review build context contents before actual builds so custom dataset/cache directories are also excluded. Do not use blanket patterns that remove `src/chequeguard/models` source code or necessary fixtures. Dataset bind mounts work despite their exclusion from build context; the mounted data never becomes an image layer.

## 6. Persistence, permissions and portability

Model-cache volume contains one `huggingface` cache, explicit `paddle` artifact subdirectories, revision/file manifests, partial-acquisition state and a download lock. SQLite volume contains DB/WAL/SHM plus job lock. Output bind mount contains uploads/crops/results/exports and runtime-verification records. Dataset bind mount is read-only. Source and model policy/configuration remain immutable in the image.

On fresh named volumes, Docker normally seeds precreated mount directories; precreate them as UID/GID 10001 in the image and verify ownership at startup. Existing volumes may have different owners. Fail with an actionable diagnostic rather than running the web app as root or recursively changing unrelated host files. Debian bind-mounted outputs must be writable by that UID via explicitly configured ownership/group/ACL. A future setup guide should explain creating the two host directories and granting narrowly scoped access; no such filesystem setup runs in Stage 3.

Use relative `./datasets` and `./outputs` defaults, both created deliberately before deployment (`create_host_path: false`). On Windows, use Docker Desktop Linux containers and run Compose from the checkout inside WSL when possible. Keep paths in WSL's Linux filesystem for intensive I/O; no hardcoded personal home directory, Windows drive or UNC path. If users choose a host path containing spaces, put it in the appropriate Compose env-file quoting syntax and inspect the rendered long-form mount. Container application code uses `pathlib` and POSIX container paths only.

Use named Linux volumes for SQLite and model caches rather than a Windows network share. Windows host Python and drive conventions do not enter SQLite artifact paths. Back up DB with the SQLite backup interface/quiesced job state and include referenced outputs/manifests; never copy only the active main WAL DB file. Export cache/DB via explicit procedures for moving machines, with hashes and permissions checked; copied runtime-verification results must be invalidated/retested on the new CPU/runtime. Never use `compose down -v` as routine shutdown because it removes persistent named volumes.

Image/library estimates remain 4–8 GiB; model cache 3–4 GiB; build temporary space 4–8 GiB; total first working budget 20–30 GiB including small data/output sets. They are estimates, not measured image size. Retain at least 15 GiB host disk margin from Stage 1 and account for Docker Desktop VM disk capacity separately. Existing Debian images already consume substantial storage; no cleanup is assumed or authorized.

## 7. Offline inference and explicit acquisition

Lifecycle, to implement later using the **same service image**, without an always-running downloader container:

1. Build CPU image after a real dependency lock exists. `diagnose` checks CPU/paths/configuration and `verify-runtime` runs isolated native import/primitive checks without weights. Failures are persisted as capabilities unavailable, not hidden by installing newer packages automatically.
2. Deliberately stop the UI workload before cache mutation. Run a one-off `app` command `acquire-models` with `APP_OFFLINE=false` and `HF_HUB_OFFLINE=0` set together for that invocation. Compose one-off runs do not publish UI ports by default. Keep the same volume mounts/UID and exclusive cache-write lock. This is a short-lived alternative use of the app service, not another deployment service.
3. Acquire only the Stage 2 checkpoint revisions and necessary tokenizer/projection/dictionary/processor files. Follow manifests, hash downloads and publish complete artifacts atomically on the model volume. Interrupted partial files never qualify for readiness. Explicit refresh/revision changes are separate actions; do not redownload complete matching artifacts.
4. Run `verify-runtime --with-models` locally against those files, including actual Persian OCR and the shared CLIP-space check, and record exact CPU/image/lock/model/settings fingerprints. Paddle becomes available only after the matching import/native/model tests pass. No universal runtime-safe flag can substitute for this evidence.
5. Start ordinary UI/inference with both offline settings restored. Load HF models via local snapshot directories with local-only options, and Paddle via explicit local model directories. Do not instantiate defaults that trigger implicit model discovery/download. Acquisition code refuses to run when offline is enabled; inference code refuses remote fallback in every mode.

The mounted cache can remain writable for manifests/locks; writable persistence is not permission for inference to download. Application adapters enforce local-only behavior; offline environment variables alone do not provide network isolation. Default Compose networking keeps the browser UI functional. No `network_mode: none` is used because it prevents the published UI connection. Stronger outbound blocking may be tested separately using host networking controls; do not claim it exists in this design. Acceptance testing must prove cached inference works when outbound internet is denied while localhost UI remains reachable.

Hugging Face cache/offline behavior is documented in [cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) and [environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables). Paddle model paths/dictionaries are checked independently; HF offline flags do not automatically constrain Paddle's downloader. Explicit file paths and no-fallback adapter behavior are mandatory.

## 8. Health, readiness and development workflow

The proposed `python -m chequeguard.healthcheck` uses Python's standard-library HTTP client to query `http://127.0.0.1:8501/_stcore/health`, with a short timeout and nonzero exit on failure. No curl dependency, framework import, model load, inference, database write or download in health checks. Streamlit documents this endpoint in its [Docker deployment tutorial](https://docs.streamlit.io/deploy/tutorials/docker).

Liveness can be healthy while inference is blocked. UI/CLI diagnostics separately expose missing cache files, incompatible runtime verification, read-only outputs, DB migration issues, insufficient resources or uncalibrated profile. No separate readiness web service is needed. Docker start period is not a model warm-up guarantee. Long analysis runs in children must not block Streamlit's health handler.

After implementation approval, the local workflow is: edit source on host → rebuild app layer inside Docker → run container-based unit/contract tests using the dev target → run explicit diagnostics/integration checks → use the single runtime container. No host pip or host Python mutation. Tests use synthetic fixtures and temporary directories, not the live DB; a dev one-off must not migrate or overwrite production data. Integration tests require an explicit flag and cached models, with downloads disabled.

Future acceptance checks must cover: identical source/config under Debian and eligible Windows/WSL2; Compose render; CPU-only wheel identity; verified absence of GPU requirement; volume persistence across recreation; readonly datasets; thread/cgroup enforcement; no implicit downloads; missing-model startup diagnostics; restart after interrupted jobs; SQLite backup/restore; local offline RTL assets; model-free tests; and actual warm/cold RSS/latency. Windows platform eligibility and native execution cannot be certified from the Debian host.

Stage 3 stops with documentation. No Dockerfile, Compose file, env file, lockfile, application, package install, build, model download or runtime verification is created/executed in this task.
