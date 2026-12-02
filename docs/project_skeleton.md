# ChequeGuard — Stage 5 project skeleton

2026-12-02 · Implementation and validation notes

This stage implements configuration, logging, a SQLite infrastructure schema,
application/Streamlit entry points, health checks and Docker startup. It implements
**no OCR, preprocessing algorithm, field extraction, CLIP/BLIP, inference, comparison,
classification or model acquisition**. Placeholder packages reserve those boundaries
without pretending that their features are available.

The design follows [architecture](architecture.md), [data flow](data_flow.md),
[proposed structure](project_structure.md) and [Docker design](docker_design.md),
with Stage 4's [verified dependency limitations](docker_setup.md). The i5-2400S's
missing AVX2/FMA and absent CUDA GPU remain constraints. Paddle is still excluded.
Python 3.11, the pinned base image and the 58-distribution hash lock are unchanged.
Source editing is followed by Docker builds/tests; no host Python packages or new
dependencies are required.

## Implemented source layout

```text
src/chequeguard/
  __init__.py               # version; no initialization side effects
  __main__.py               # CLI and exec-based Streamlit launch
  config/settings.py        # frozen dataclasses, TOML and env loading
  core/errors.py            # expected configuration/startup/storage errors
  core/logging.py           # application logger; UTC, console and rotation
  core/startup.py           # directory/runtime/log/database initialization
  core/health.py            # liveness versus infrastructure readiness
  storage/database.py       # per-operation connections and schema version 1
  ui/app.py                 # simple Persian RTL status page
  preprocessing/            # reserved, no algorithms
  ocr/                      # reserved, unavailable
  extraction/               # reserved, no field extraction
  multimodal/               # reserved, no model loading or inference
  decision/                 # reserved, no classifications
configs/defaults.toml
tests/
  test_check_environment.py # retained Stage 4 diagnostic tests
  support.py               # unique temporary storage, no live-volume access
  unit/                    # settings, paths, logging, database and startup
  integration/             # CLI subprocesses and Streamlit AppTest
  fixtures/README.md       # fixture policy, no banking data
reports/README.md          # curated-report policy, no generated results
```

Package markers are present for discovery. Application source is copied into the
image under `src/`; Docker sets `PYTHONPATH` to that source root. There is no editable
host install or packaging-tool dependency added just for the skeleton. Existing
scripts remain as compatibility entry points or standalone environment tooling.
The runtime image excludes tests; the `validation` target adds them without changing
the dependency graph.

Dataset and generated/model/cache directories are **runtime storage**, not tracked
source scaffolding. The existing ignored `datasets/` is the read-only dataset mount;
models/cache/SQLite/outputs remain named volumes. This intentionally adjusts the
sample tree in the prompt to match the approved data-outside-image architecture.
Future generated data belongs under persistent outputs, not the read-only dataset.
`reports/` is trackable for reviewed non-sensitive reports; no private data is added.

## Configuration and paths

`Settings.from_env()` loads packaged `configs/defaults.toml` and then explicit
environment overrides. It returns frozen dataclasses and resolves paths with
`pathlib`. It does not create directories, open logs/databases or import ML libraries.
Tests may supply an environment mapping and base directory instead of mutating the
host environment. Malformed TOML, invalid booleans/integers, unknown logging levels,
online/GPU/OCR-enabled requests and contradictory offline flags are rejected.

Compose reads the local `.env` for interpolation and explicitly forwards the
supported knobs. Python does not search for or execute `.env` files; no dotenv
package is installed. `LOG_LEVEL`, `LOG_MAX_BYTES`, `LOG_BACKUP_COUNT` and
`SQLITE_BUSY_TIMEOUT_MS` join the existing port/CPU/memory/dataset variables in
`.env.example`. Copying the example must not overwrite an existing `.env`.

Python settings also accept `APP_DATA_ROOT`, `MODEL_CACHE_ROOT`, `CACHE_ROOT`,
`DB_ROOT`, `SQLITE_PATH`, `DATASET_ROOT`, `OUTPUT_ROOT`, `LOG_ROOT` and internal
Streamlit address/port settings. Current Compose keeps the container roots fixed to
the mounted paths supplied by the Dockerfile. To customize them, update the mounts
and forwarded environment together; a host Windows drive path belongs only in
Compose's dataset source, never in the application's database path.

Relative roots resolve under `APP_DATA_ROOT`, itself relative to the process base
directory. A relative `SQLITE_PATH` resolves under `DB_ROOT`; a relative `LOG_ROOT`
resolves under `OUTPUT_ROOT`. Absolute paths are accepted from the container
environment, not hardcoded in application Python. Resolved SQLite paths must stay
inside the DB root, logs inside outputs, and writable roots must not overlap each
other or the dataset (except logs intentionally nested in outputs). Resolving
symlinks before containment checks prevents accidental database-path escape.

Startup explicitly validates that the dataset exists and can be accessed, creates
only writable directories and uses temporary files to verify their write access.
It never creates a missing dataset implicitly, changes host ownership, downloads
data/models or writes to the dataset. Permission/mount failures stop startup with a
typed error instead of continuing with misleading readiness.

## Startup, CLI and logging

`python -m chequeguard` defaults to `serve`. Startup loads settings, sets numerical
thread/offline environment variables before any future native import, prepares
paths, configures logging and initializes SQLite. It then execs Streamlit so signals
reach the server without an extra shell. CPU-only/offline/unavailable-OCR settings
are enforced. No inference worker or task queue is introduced in this stage.

Commands:

- `serve`: initialize infrastructure, then launch the packaged Streamlit page.
- `init-db`: explicitly perform the same idempotent infrastructure initialization
  and print readiness JSON; useful for a fresh volume, not a destructive reset.
- `status`: read current directory/database readiness without creating/migrating
  the database. JSON explicitly marks analysis/OCR/models unavailable.
- `health`: query only local Streamlit HTTP liveness with proxy bypass and a short
  timeout; no models, database writes or initialization.
- `check [options]`: retain the Stage 4 isolated native environment diagnostic.
- `--version`: report application skeleton version `0.1.0`.

The container also accepts `python ...`/`python3 ...` tooling commands for the
documented Docker test workflow. They validate runtime settings but do not perform
application/DB initialization. This keeps tests away from live storage.

Logs use the `chequeguard` logger, UTC timestamps, stderr and UTF-8 rotating files
under `OUTPUT_ROOT/logs/chequeguard.log`. Defaults are 1 MiB per file and three
backups. Setup replaces only its own handlers; repeated UI startup does not add
duplicates or reconfigure the root/Streamlit logger. No raw submissions, environment
dump, banking data or credentials are logged by this stage. Expected failures exit
with code 2; unexpected startup failures log a diagnostic and exit 1.

## SQLite lifecycle

`Database` stores only a resolved path and timeout, not a global open connection.
Each operation opens and closes its own connection with foreign keys enabled and
a configurable busy timeout. Explicit transaction contexts commit on success and
roll back on failure. SQLite connections are never shared between Streamlit sessions
or threads; the cached application object holds only settings/database metadata.

Schema version 1 contains `schema_migrations(version, applied_at)` and
`app_metadata(key, value)`. There are no analysis/document tables or fabricated
results. Initialization is serialized with `BEGIN IMMEDIATE`, uses WAL on the local
volume, and records UTC migration metadata. Repeated initialization preserves the
original migration row and metadata values. Unknown unversioned tables or a newer
schema cause refusal before journal-mode changes; no table is dropped or replaced.
Future schema changes will need explicit reviewed migrations, not silent resets.

`status` uses SQLite read-only mode and refuses a missing/uninitialized DB; it does
not create an empty file. Normal SQLite WAL shared-memory bookkeeping can still be
managed by SQLite itself. Readiness is an infrastructure probe, not a full financial
data-integrity audit. Backup must use SQLite's backup API or a quiesced procedure,
including persisted sidecars where appropriate; do not copy only a live WAL file.

## UI, health and Docker

The UI shows the project name, Persian RTL infrastructure status and a clear notice
that document analysis is not implemented. It has no upload form, analysis button,
classification or generated evidence. Static CSS contains no user-interpolated HTML.
Expected/unexpected infrastructure failures show a generic message, with details
in the application log. No external fonts or frontend build pipeline is needed.

`st.cache_resource` caches only the initialized application metadata. Reruns check
readiness without holding a SQLite connection. Idempotent initialization permits
both the CLI startup and the first UI session to initialize safely. The Streamlit
AppTest exercises this real render/rerun path, rather than checking only imports.

Compose still runs one nonroot Linux amd64 CPU container, now tagged
`chequeguard:stage5-cpu`. Default CPU/memory limits, persistent volume names,
read-only dataset and bounded restart policy are retained. The health check is now
`python -m chequeguard health`. Liveness can be healthy while analysis is unavailable;
`status` separately reports infrastructure readiness and false capability flags.
The Stage 4 hash lock and minimal OS dependencies are unchanged.

Source/config/test allowlists were added to `.dockerignore`; model weights,
credentials, datasets, output logs and SQLite files remain outside image context and
Git. The Stage 4 scripts forward to the new package where applicable. Windows uses
the same Linux container paths/source/configuration under Docker Desktop/WSL2; no
native Windows Python is involved. Windows runtime validation remains outstanding.

## Run and test entirely through Docker

Debian or WSL2 Bash, from the checkout root:

```bash
cp -n .env.example .env
mkdir -p datasets
docker compose config --quiet
docker compose build app
docker compose up -d app
docker compose exec app python -m chequeguard status
docker compose exec app python -m chequeguard health
docker compose exec app python -m pip check
docker build --target validation -t chequeguard:stage5-validation .
docker run --rm --network none chequeguard:stage5-validation python -m unittest discover -s tests -v
```

For PowerShell, use the guarded `Copy-Item` and `New-Item` commands in
[README](../README.md); the Docker commands are identical. Use
[localhost:8501](http://localhost:8501) to view the skeleton. Rebuild after source or
TOML changes. Use `docker compose logs --tail=100 app` to inspect startup and
`docker compose stop` for routine shutdown. Do not remove persistent volumes.

Unit/integration tests use unique temporary directories, temporary SQLite files and
synthetic strings. They run in a no-network validation container with no production
volumes. ML packages are not imported by the application/startup/UI tests; no large
models are loaded or downloaded. Tests cover invalid config, relative/symlink path
handling, directory preparation, database idempotence/rollback/connection closure,
schema preservation, logging duplication/rotation, CLI failures/read-only readiness
and Streamlit reruns. The six Stage 4 diagnostic failure-handling tests remain.

## Validation results

Validated on the Debian CPU host on 2026-12-02:

- Runtime and validation Docker image builds succeeded using the unchanged dependency lock.
- All **31 tests passed** in the network-disabled validation container (5.947 seconds).
- Compose started successfully and reported the application container healthy.
- CLI health succeeded; readiness reported datasets/directories/database ready and
  analysis/OCR/models-loaded flags false. `pip check` reported no broken requirements.
- SQLite migration timestamp and application metadata survived container recreation
  unchanged (JSON values compared independently of key ordering).
- A fresh-process test verified that importing the CLI and UI imports no ML
  frameworks and creates no storage. No model checkpoints were downloaded.
- Docker-based AST/TOML checks and current README/skeleton document links and code
  fences passed; Git whitespace validation passed.

Paddle remains unavailable because of the Stage 4 CPU instruction failures. Windows
Docker Desktop/WSL2 was not available for execution testing; portability is designed
but unverified there. No pretrained inference claim is made by this stage.
