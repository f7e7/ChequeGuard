# ChequeGuard — proposed project structure

Stage 5 status: [implemented skeleton](project_skeleton.md) describes the actual
package boundaries, TOML defaults, Docker entry point and tests. The larger tree
below remains a future design; analysis/model modules are not implemented yet.

Stage 3 · Design only. Repository name: `cheque-guard`; the current folder need not be renamed. This tree specifies future files, **not directories/files created by this stage**, except the requested documentation. Read [architecture](architecture.md), [data flow](data_flow.md) and [Docker design](docker_design.md).

## 1. Future source tree

```text
cheque-guard/
  Dockerfile
  docker-compose.yml
  .dockerignore
  .env.example
  .gitignore
  .gitattributes
  pyproject.toml
  requirements/
    runtime.in
    build-linux-amd64-py311.lock
    runtime-linux-amd64-py311.lock
    dev-linux-amd64-py311.lock
    provenance.json
  config/
    models.json
    profiles.json
    templates.json
  src/chequeguard/
    __init__.py
    __main__.py
    settings.py
    domain.py
    coordinator.py
    stage_runner.py
    diagnostics.py
    healthcheck.py
    intake.py
    preprocessing.py
    normalization.py
    extraction.py
    comparison.py
    fusion.py
    explanations.py
    artifacts.py
    models/
      registry.py
      acquisition.py
      ocr.py
      embeddings.py
      captions.py
    storage/
      database.py
      repository.py
      migrations/
        001_initial.sql
    ui/
      app.py
      views.py
      presentation.py
      assets/
        rtl.css
        fonts/
  tests/
    unit/
    contract/
    integration/
    fixtures/
  docs/
    environment_report.md
    dependency_compatibility.md
    model_selection.md
    scientific_background.md
    model_comparison.md
    architecture.md
    project_structure.md
    data_flow.md
    docker_design.md
  datasets/                 # host data, ignored; not built into image
  outputs/                  # host-visible reports/artifacts, ignored
```

This is a moderate layered Python package, not a generic enterprise framework. Closely related functionality stays in one module until complexity justifies splitting it. No frontend build pipeline, API service, repository-per-module, task broker or separate container per model.

## 2. Ownership and dependency rules

- `domain.py`: dataclasses/enums for requests, OCR spans, field evidence, stage errors and results. Standard library only where practical; no framework objects cross the stage boundary.
- `settings.py`: typed environment validation, paths and resource limits. Reads immutable model/profile definitions from packaged `config`; environment changes select profiles and resource settings, not hidden scientific thresholds.
- `coordinator.py`: admission/global lock, job lifecycle, persistence calls and decision orchestration. `stage_runner.py`: subprocess execution, timeouts, cancellation and bounded protocol; no network service.
- `intake.py`/`preprocessing.py`: safe image loading and deterministic derived images with coordinate mappings. `normalization.py`, `extraction.py`, `comparison.py`, `fusion.py`: field-specific pure logic, tested without ML imports.
- `models/registry.py`: local manifest paths, compatibility/readiness state and model identities. `acquisition.py`: explicitly invoked online-only acquisition, file verification and atomic publication. Inference adapters can only load validated local artifacts.
- `models/ocr.py`: lazy Paddle import, explicit Persian mobile selection and native runtime checks; capability remains blocked until verified. `embeddings.py`: original image tower reuse and multilingual text projection; optional English baseline. `captions.py`: BLIP caption generation with recorded bounded settings, no ITM interface.
- `storage/`: migration runner and SQL operations. No ORM or external database is necessary. `artifacts.py`: immutable relative references, hashes, atomic file moves and bounded cache retention.
- `ui/`: presentation plus coordinator calls; no independent comparison rules. `diagnostics.py` and `healthcheck.py` provide CLI/readiness and liveness respectively.

## 3. Packaged configuration versus runtime data

`config/models.json` records exact checkpoint IDs/revisions from Stage 2, required file lists, adapters, preprocessing/dictionaries and licenses. Expected SHA256 values will be filled only from actually verified artifacts at acquisition; do not invent hashes. Downloaded manifests are persisted alongside the cache and matched against this specification.

`config/profiles.json` defines full/ablation required stages/fields, parser and fusion versions, and calibration status. No unvalidated universal cosine threshold is supplied. `config/templates.json` defines reviewed bank aliases, field regions/anchor rules and unit/calendar provenance. Unknown templates remain unresolved. These files are versioned source and included in the image; changing them requires an image rebuild so old analysis provenance remains reproducible.

`requirements/runtime.in` records direct bounded dependencies. The future lock contains all exact transitive versions, hashes and CPU wheel provenance after graph resolution. Stage 1 candidates are inputs, not an already completed lock. `provenance.json` records indexes, interpreter/ABI/platform and resolver/base-image identity. A dev target adds test tooling while using the identical runtime lock.

## 4. Runtime filesystem contract

| Container path | Persistence/type | Contents and owner |
| --- | --- | --- |
| `/opt/chequeguard` | Image, application user readable | Installed application/config/UI assets; never a source bind mount in default mode |
| `/var/lib/chequeguard/models` | Named `model-cache` volume | Hub/Paddle files, manifests, download locks; app UID 10001 |
| `/var/lib/chequeguard/db` | Named `sqlite-data` volume | SQLite DB, WAL/SHM, migrations metadata, job lock; app UID 10001 |
| `/data/datasets` | Read-only configurable bind mount | User-managed dataset, never modified by app |
| `/data/outputs` | Read-write configurable bind mount | Upload copies, derived crops, stage results, exports, runtime verification records |
| `/tmp/chequeguard` | Ephemeral writable directory | Active-job scratch files, bounded by intake/stage limits and cleaned after use |
| `/home/chequeguard` | Image user's writable home | Small incidental settings only; no durable models/database |

Named volume keys are Compose project-scoped; use a stable Compose project name so changing a checkout folder does not appear to lose data. No machine-specific absolute host path is stored in configuration or database. Container paths are Linux paths on both Debian and Windows.

## 5. CLI and tests to implement later

Proposed `python -m chequeguard` subcommands: `ui`, `diagnose`, `verify-runtime`, `acquire-models`, `analyze`, `export`, `backup`, `migrate` and `test` (dev target only). Every command uses the same settings, manifests and domain services. `ui` launches Streamlit using the packaged UI file and propagates termination signals; it does not start a second web API. Normal inference never calls acquisition.

Unit fixtures cover Persian/Arabic digits, name normalization, rial/toman conversion, amount words, Solar Hijri boundaries, unknowns, comparison/fusion precedence and coordinate mappings. Contract tests use fake OCR/embedding/caption adapters and a temporary SQLite/file store, including interrupted jobs and unavailable stages. Integration tests require an explicit flag and existing cached models; test collection must not import/load frameworks or fetch artifacts. Keep only tiny synthetic non-sensitive image fixtures in the image/source.

The dev image target includes tests; the runtime target excludes them. Code edits lead to a rebuild with source baked into the image; reuse the dependency layer. No mandatory source bind mount, host pip or second development container is needed.

## 6. Repository hygiene

Future `.gitignore` and `.dockerignore` exclude `.env`, datasets, outputs, downloaded model/cache files, database sidecars, temporary uploads, Python environments and credentials. `.env.example` contains no real tokens. `.gitattributes` enforces LF for Python/Docker/shell files; user documents stay UTF-8. Bundle a redistribution-compatible local Persian font with its notice when selected, not an external CDN.

Only the four requested architecture documents are created in Stage 3; this proposed tree must not be mistaken for an implementation status report.
