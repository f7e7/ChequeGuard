# ChequeGuard

«طراحی و پیاده سازی روشهای تشخیص ناسازگاری معنایی میان متن و تصویر به کمک مدلهای چندوجهی (کاربرد آن در ثبت چک یا اسناد معتبر)(تحلیل و مقایسه)»

**Defense scope.** The offline CPU demo provides multilingual CLIP similarity,
optional BLIP captions and checks on independently submitted amounts.
Persian OCR and automatic acceptance remain unavailable. For measured results,
limitations and a demo sequence, see the [defense audit](reports/defense_audit.md).
Start with [installation](docs/installation.md) and the [Persian manual](docs/user_manual.md).

Academic research into inconsistencies between Iranian financial-document images
and independently supplied text. Stages 1–3 contain the hardware, scientific and
architecture reports in [docs](docs/).

Stage 5 adds the application skeleton: typed configuration, UTC rotating logs,
SQLite initialization, a CLI, health/readiness checks and a minimal Persian
Streamlit page. It uses the validated CPU-only Python 3.11 Docker environment
and unchanged dependency lock from Stage 4.

See [project skeleton](docs/project_skeleton.md), [installation](docs/installation.md)
and the historical [Docker compatibility results](docs/docker_setup.md).

PaddlePaddle 3.3.0 and 3.0.0 both raised an illegal-instruction signal on the
target i5-2400S. PaddlePaddle/PaddleOCR/PaddleX are therefore excluded from the
default image. End-to-end Persian OCR remains unverified on this CPU.

Stage 6 adds a reproducible synthetic dataset of 500 image–registration pairs for
development and evaluation. The generator and validation run in Docker, and the
generated images and manifest live locally under `data/generated/`. See the
[dataset design and commands](docs/dataset_design.md) and
[measured dataset statistics](docs/dataset_statistics.md).

Stage 7 adds bounded image intake, configurable preprocessing, and lossless
artifacts that retain the original image and its coordinate mapping. See the
[preprocessing API and Debian measurements](docs/image_preprocessing.md).

Stage 8 adds the optional Persian OCR adapter and a model-free CPU runtime
probe. The selected native Paddle wheel still fails on the Debian i5-2400S.
See [OCR integration](docs/ocr_integration.md) and the
[initial evaluation](reports/ocr_initial_evaluation.md) for verified scope and options.

Stage 9 adds [deterministic Persian normalization](docs/text_normalization.md) and
[structured field extraction](docs/field_extraction.md), including exact comparison
of numeric and written amounts in rials when both units are explicit.

Stage 10 adds [offline multilingual CLIP similarity](docs/clip_integration.md) as
supplementary semantic evidence. The [initial CLIP evaluation](reports/clip_initial_evaluation.md)
reports scores for four synthetic comparison conditions.

Stage 11 adds [offline BLIP Base image captioning](docs/blip_integration.md) as
supplementary evidence. The [initial caption evaluation](reports/blip_initial_evaluation.md)
records useful descriptions alongside incomplete or incorrect captions.

Stage 12 adds the [evidence fusion engine](docs/decision_engine.md) and
[decision rules](docs/decision_rules.md). Without a validated acceptance
profile, matching evidence can be reported but cannot auto-pass.

Stage 13 reports a [held-out comparison and ablation](reports/evaluation_report.md)
with a [reproducible protocol](docs/evaluation_methodology.md). Native OCR remains
blocked; OCR-dependent metrics use an explicitly labeled transcript diagnostic.

Stage 14 adds a [Persian RTL document workflow](docs/user_guide.md): upload and
preview a document, run local analysis using cached models, inspect the evidence,
and reopen results from SQLite history. See the [UI design](docs/ui_design.md).

Stage 15 records [final QA](reports/final_qa_report.md), the
[security review](reports/security_review.md), and [CPU measurements](reports/performance_report.md).
Read the [known limitations](docs/known_limitations.md) before relying on an analysis.

The Stage 16 [academic report](docs/final_academic_report.md), [Word edition](docs/final_academic_report.docx), [technical documentation](docs/technical_documentation.md),
[Persian user manual](docs/user_manual.md), and [project summary](reports/final_project_summary.md) collect the verified implementation and experimental findings.

## Run (Debian or WSL2 Bash)

From a clean, synchronized checkout with Docker Engine/Desktop and Compose v2:

```bash
cp -n .env.example .env
mkdir -p datasets
docker compose config --quiet
docker compose build app
docker compose up -d app
docker compose exec app python -m chequeguard status
```

Open [localhost:8501](http://localhost:8501). The app supports partial local
analysis. OCR remains unavailable on this host, and no validated acceptance
profile is shipped. Cached CLIP and BLIP weights are optional and are never
downloaded automatically. Compose mounts the model cache read-only; seed it
with the separate acquisition command. Use the [Persian user guide](docs/user_guide.md) to
prepare the model cache and start a synthetic analysis. The SQLite volume stores
completed evidence snapshots; it does not retain the uploaded image. Keep volumes
on routine shutdown with `docker compose stop`. No host Python installation is
needed.

In Windows PowerShell, replace the first two commands with:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force datasets | Out-Null
```

Then use the same Docker commands. Docker Desktop must use Linux amd64 containers
with the WSL2 backend; an actual Windows run has not been verified here.

## Test and diagnose (inside Docker)

```bash
docker build --target validation -t chequeguard:ui-validation .
docker run --rm --network none chequeguard:ui-validation python -m unittest discover -s tests -v
docker compose exec app python -m chequeguard health
docker compose exec app python -m pip check
docker compose run --rm app check
docker compose logs --tail=100 app
```

Default tests use unique temporary databases/directories, synthetic values and no models.
`health` checks HTTP liveness; `status` checks the existing infrastructure without
initializing a database. `docker compose run --rm app init-db` explicitly initializes
the infrastructure schema idempotently; normal startup already does this.
