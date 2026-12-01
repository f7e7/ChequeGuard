# ChequeGuard — Docker-first application architecture

Stage 3 · 2026-12-01 · Design specification only

Academic title: «طراحی و پیاده سازی روشهای تشخیص ناسازگاری معنایی میان متن و تصویر به کمک مدلهای چندوجهی (کاربرد آن در ثبت چک یا اسناد معتبر)(تحلیل و مقایسه)»

## 1. Decisions and constraints

Use one Linux amd64 application container, one Streamlit server, local CPU-only models and SQLite. No API server, task broker, Redis, Kubernetes or separate database container is needed. Application source and versioned configuration belong in the image; model artifacts, SQLite and analysis outputs persist outside its writable layer. The dataset is a read-only bind mount. Environment variables supply runtime settings.

This design incorporates all existing reports: [environment](environment_report.md), [dependencies](dependency_compatibility.md), [model selection](model_selection.md), [scientific basis](scientific_background.md), [evaluation protocol](model_comparison.md). Component names and proposed files are future interfaces, not existing implementations.

Baseline hardware is the verified i5-2400S with four cores, ~31 GiB RAM, AVX but no AVX2/FMA/F16C, and no CUDA GPU. Python 3.11/glibc Docker with CPU PyTorch is the candidate platform. Stage 1's package versions and Stage 2's checkpoints are not runtime-certified. Containerization/WSL2 cannot add instructions. Default FP32, batch one, two computation threads, one active analysis and a proposed 12 GiB container memory limit remain subject to measurements. No GPU configuration is required or included.

## 2. Boundaries and responsibilities

The UI calls an application coordinator; the coordinator works with typed domain records, deterministic services, model adapters and persistence adapters. Domain comparison/fusion code must not import Streamlit, torch or Paddle. Model adapters must not write verdicts directly or silently download missing artifacts.

| Component | Responsibility and outputs | Boundary |
| --- | --- | --- |
| Image intake | Validate decoded type, byte/pixel limits and frame count; return source identity and canonical RGB image | Pillow decoding; no remote URLs or arbitrary file paths |
| Preprocessing | Apply EXIF orientation once; bounded OpenCV operations, quality flags and coordinate transforms | Preserve original bytes and crop-to-original mapping |
| OCR adapter | Verified Persian PP-OCRv5 detector/recognizer; text, boxes, scores and stage metadata | Lazy import only in isolated stage process after compatibility gate |
| Persian normalization | Field-specific digits/letters/spacing normalization with original strings retained | Pure Python; identifiers remain strings |
| Field extraction | Deterministic template/anchor/regex assignment with amount-word/date parsers | Unknown layouts/ambiguous values stay unresolved |
| Embedding adapter | Shared original ViT-B/32 image tower, original English baseline and multilingual text encoder | One image embedding reused; compatible preprocessing/space required |
| Caption adapter | Bounded BLIP Base English caption generation | Captioning only, no ITM logit or invented field values |
| Comparison | External field equality and separately labelled internal numeric/words constraints | Integer rials and explicit calendar/unit evidence |
| Evidence fusion | Apply versioned decision list and required-stage/quality policy | No LLM judge, no uncalibrated probability arithmetic |
| Explanation | Produce structured reasons plus deterministic Persian text templates | Quotes raw evidence and identifies missing/uncertain evidence |
| Repository/artifact store | SQLite transactions and portable file references | Files outside DB, no serialized model objects in DB |
| Streamlit presentation | Persian RTL form, progress, evidence crops, final label and history/export | No direct framework loading in reruns |

Use Transformers for CLIP/BLIP and Sentence-Transformers for the selected multilingual text modules. OpenCLIP is an optional explicitly tested implementation-control adapter, not an additional resident default dependency/model. No different LAION image tower is paired with the original-CLIP-aligned text encoder merely because dimensions match.

## 3. Process and memory design

One container may contain several **processes** without becoming a microservice deployment. The long-lived Streamlit process owns the coordinator and lightweight state, not model instances. It submits a job to one local supervisory thread; exactly one job may execute globally. A nonblocking process-shared file lock under the database volume prevents overlap from another browser session or CLI instance. Busy submissions get an explicit response, not an unbounded queue.

For each job, the supervisor spawns serial stage subprocesses using the same installed Python environment: OCR, embeddings, then captioning. A stage exits before the next loads, returning JSON/artifact references with bounded payloads. Stage subprocesses reclaim native allocations on exit; loading models for a new job adds latency, which is an accepted old-CPU memory tradeoff. Cache completed image-stage results on disk so repeated comparisons against the same image need not reload every model. Within the embedding process, share the original image tower for English and multilingual scoring.

The supervisor never calls Streamlit APIs. UI reruns read SQLite job progress. Cache only the thread-safe coordinator via an appropriate `st.cache_resource` facility; store job IDs in session state, not large image/model objects. Shared cached resources must be safe across sessions; see [Streamlit caching contract](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource). Use APIs available in the pinned release rather than assuming new documentation features.

Set numerical thread environment variables before native imports, torch intra-op threads to the configured value, torch inter-op threads to one, OpenCV threads to one and Paddle CPU threads explicitly. Do not fork after importing native frameworks; launch fresh Python subprocesses. No dataloader workers. A cgroup CPU limit controls CPU time, not the number of threads a library creates.

Cancellation terminates the current stage process group, waits for cleanup and marks the run cancelled. Stage timeouts are configurable, conservative and measured later. SIGTERM stops accepting work, terminates/reaps children and persists interrupted status within the grace period. A hard OOM/SIGKILL may prevent cleanup; recover stale running jobs at the next startup under the global lock. No automatic endless retry of an illegal-instruction crash.

## 4. Domain contracts and classification

`AnalysisRequest` contains an immutable image reference/hash, submitted free text/typed fields, language/unit/calendar declarations and a named analysis profile. Keep external registration evidence independent from OCR/captions. `StageResult` contains stage/version, status, timing, artifact references, provenance and error code. `FieldEvidence` contains raw/normalized image and submitted values, boxes, confidence, parse status and rule result. `AnalysisResult` contains final label, coverage, reasons, stage statuses, internal/external findings and all version references.

Field states: `equal`, `different`, `missing`, `ambiguous`, `unreadable`, `not_applicable`. Stage states: `pending`, `running`, `succeeded`, `blocked`, `failed`, `cancelled`, `skipped`. A skipped required stage is never success.

Final domain enum is exactly **consistent**, **inconsistent**, **uncertain**:

1. A supported exact field contradiction produces `inconsistent`, even if other fields/stages are unresolved. Retain `review_required=true` when coverage is incomplete. Inconsistency detected is not a claim that the rest of the document was verified.
2. Otherwise, missing/low-quality required fields, failed/unverified required stages, ambiguous parsing, missing policy calibration or contextual concern produce `uncertain`.
3. Otherwise, all required comparable fields equal, required stages succeeded and context policy satisfied produce `consistent`, scoped to the named fields/profile. It means no inconsistency detected within that scope, not document authenticity.

High CLIP similarity or plausible captions cannot override `different`. Low similarity/caption disagreement adds contextual concern; it does not invent an exact contradiction. No caption supplies an absent amount/name/date. Scores are evidence, not calibrated financial risk probabilities.

The default full profile requires verified OCR, exact fields, multilingual CLIP and BLIP completion. English CLIP is an evaluation baseline; optional ablations have distinct profile IDs/required-stage sets and cannot masquerade as full analysis. Profile configurations are versioned in the image. Numerical thresholds remain unset until validation: an uncalibrated profile may expose raw experimental evidence and detected supported mismatches, but cannot emit an automatic `consistent`. Profile changes produce a new version, not a mutable historical result.

## 5. Compatibility and readiness

A diagnostic command must test the actual image on the actual CPU: imports and primitive operations first, then explicit cached-model smoke tests. Native tests run in children so SIGILL can be captured without killing the UI. A verification record includes CPU flags/fingerprint, runtime platform, installed dependency/lock digest, model revision/hash/dictionary/preprocessing, adapter settings and passed checks. Any relevant change invalidates that capability's record. A Boolean environment flag alone cannot certify Paddle.

Default OCR mode is `verified_only`: load Paddle only when its matching verification record exists. Missing/failed verification blocks OCR and full readiness; the UI still works for diagnostics/history. There is no silent fallback to another OCR engine and no assumption that disabling oneDNN fixes import-time failures. Verification metadata cannot be copied from a newer CPU as proof for this one.

Separate **liveness** (Streamlit HTTP responds) from **readiness** (configuration/storage valid, required model manifests present, matching runtime verification and usable policy). Startup validates manifests without loading large models. Docker health check tests only liveness; UI/CLI diagnostics display readiness and concrete blocking reasons. Missing models never trigger downloads from the UI.

## 6. Persistence and reproducibility

SQLite stores metadata/evidence and statuses. Proposed entities: `schema_migrations`, `documents`, `submissions`, `analysis_runs`, `stage_runs`, `field_evidence`, `findings`, `artifacts`, `model_manifests`, `runtime_verifications`. Use UUIDs, UTC timestamps, foreign keys, schema versions and bounded JSON for structured stage metadata. Solar Hijri source dates remain explicit domain values; UTC storage applies to system timestamps.

Store normalized money as Python integers. Validate any SQLite INTEGER insertion against signed 64-bit bounds; oversized amounts remain rejected/ambiguous or use an explicit decimal-string representation, never float coercion. Preserve ID strings/leading zeros. Persist raw and normalized field evidence separately. Pandas is for presentation/evaluation/export, not the canonical monetary or decision representation.

Use per-operation connections, short transactions, foreign keys, a bounded busy timeout and local-volume WAL. Serialize writes when necessary; no global SQLite connection shared across UI/worker threads. WAL and SHM sidecars must share the persisted DB directory. Use SQLite backup API or a quiesced backup, not a live copy of only the main file. WAL requires same-host filesystem semantics; see [SQLite WAL guidance](https://www.sqlite.org/wal.html). No Windows network share or NFS database mount.

Artifacts are immutable, content-addressed where appropriate and referenced as logical `artifact_id` plus relative path under a configured root; do not persist `/home/...` or Windows drive paths. Include code/image/lock digest, model manifest hashes, preprocessing/parser/profile versions, seed/decoding settings and input fingerprints for repeatability. Do not claim bit-identical outputs across all platforms; record measured tolerances.

## 7. Persian UI and operational limits

Persian labels and RTL layout with locally bundled font assets; isolate numbers, hashes and paths in LTR spans. Maintain Unicode logical order in SQLite/JSON; do not reverse stored strings to imitate display. Users see image/crop evidence, submitted and OCR values, unit/calendar, comparison outcome, caption marked as generated support, and contextual concerns. Escape submitted/OCR text before rendering; RTL styling must not interpolate raw text into HTML. No CDN fonts needed offline.

Support PNG/JPEG and one image per analysis initially; PDF/TIFF/multipage documents are out of baseline scope until their parsers/limits are separately designed. Proposed bounds are in [data flow](data_flow.md). Health/readiness and operational errors remain distinct from scientific classifications. Localhost exposure fits a single-user academic tool; multiuser authentication/remote publishing is outside this stage.

Default one-worker inference fits the existing memory budget in principle, not by benchmark proof. Retain Stage 1 disk allowances and review image/cache growth before adding datasets. Optional GPU support is deferred; the default image/config does not depend on drivers, device mounts, CUDA packages or external inference.

See [project structure](project_structure.md), [data flow](data_flow.md) and [Docker design](docker_design.md). No application or deployment files are implemented in Stage 3.
