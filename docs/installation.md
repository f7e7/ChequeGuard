# ChequeGuard — local Docker installation

Current entry point: Stage 5 now serves the [application skeleton](project_skeleton.md).
Use the current [README run/test commands](../README.md). The Stage 4 dependency and
Windows prerequisites below remain relevant; old `stage4-*` tags describe that
historical environment, not the current Compose image (`stage5-cpu`).

Stage 4 · 2026-12-01. The image provides an environment landing page and model-free
diagnostics only. No application analysis or checkpoint acquisition exists yet.
Paddle/Persian OCR is unavailable after two native wheel failures on the Debian CPU.
See [Docker setup/results](docker_setup.md), [hardware](environment_report.md), and
[model choices](model_selection.md).

## Debian Linux

Prerequisites: working Docker Engine, Compose v2 plugin, Git, an amd64 CPU with a
compatible native wheel path and sufficient disk/RAM. The inspected host already
has Docker 26.1.5 and Compose 2.26.1; do not reinstall them or modify host Python.
Initial build needs internet for the base image, Debian runtime library and Python
wheels. No model files are downloaded. Allow the Stage 1 working-space margin;
the actual Stage 4 image measurement is in the setup report.

In a Bash terminal, use an existing checkout or clone once:

```bash
git clone https://github.com/f7e7/ChequeGuard.git
cd ChequeGuard
git status
git fetch origin
git pull --ff-only origin main
docker version
docker compose version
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

For the existing local project, start with `cd` into its root; **skip clone**. Run
pull only after confirming the worktree is clean and the branch is appropriate;
preserve user changes and stop on unexpected divergence/conflicts. Put only intended
local dataset material in `datasets/`; it is ignored by Git and mounted read-only.
Review `.env` before changing limits/port/path. `cp -n` keeps any existing settings.

Open [http://localhost:8501](http://localhost:8501) for the local Persian document
interface. The [user guide](user_guide.md) covers synthetic uploads and the
separate model-cache acquisition step; the Compose app mounts it read-only.
The environment command does not load models, and Persian OCR remains
unavailable. Read the [known limitations](known_limitations.md) before use.

Stop with `docker compose stop`. Recreate/build after source or environment changes;
source is baked into the image, never imported from host Python. Do not run
`sudo pip`, create a host ML environment, install CUDA or use Docker volume deletion
as a troubleshooting shortcut.

## Windows Docker Desktop with WSL2 (recommended shell)

Use Docker Desktop's **Linux containers** and WSL2 backend on an eligible supported
Windows installation. WSL >=2.1.5, virtualization/SLAT and adequate VM RAM/storage
are prerequisites; check [official Windows requirements](https://docs.docker.com/desktop/setup/install/windows-install/).
The old Debian CPU's virtualization capability does not prove Windows 11 CPU
eligibility. Windows ARM64 and native Windows containers are outside this lock target.

In Windows PowerShell, inspect (do not reinstall an existing working setup):

```powershell
wsl --version
wsl --list --verbose
docker version
docker compose version
```

If WSL2/Docker Desktop is not installed, enable/install it following the linked
official instructions before these project commands. Enable the intended distro
under Docker Desktop **Settings → Resources → WSL Integration**. Docker must report
a Linux daemon. Allocate sufficient WSL resources for the proposed 12 GiB container
limit plus VM/Windows overhead; lower the container limit only with new measurements.

Open the WSL Linux distribution's Bash terminal. Keep the checkout/dataset in its
Linux filesystem, not a network share or `/mnt/c` for intensive I/O. Run **the same
Debian command block above**; the same Compose file and Linux amd64 image are used.
No Windows Python, PyTorch or Paddle installation is required. The Windows browser
can normally reach [localhost:8501](http://localhost:8501) through Docker Desktop.
If it cannot, check Docker Desktop/WSL networking and the published localhost port;
do not expose the service publicly as a workaround.

## Windows PowerShell alternative

With Git and Docker Desktop already working in Linux-container mode, the same
configuration also supports a PowerShell checkout. Paths are relative to the project
Compose file and mounts use long form; container code only sees Linux paths.

```powershell
git clone https://github.com/f7e7/ChequeGuard.git
Set-Location ChequeGuard
git status
git fetch origin
git pull --ff-only origin main
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force datasets | Out-Null
docker compose config --quiet
docker compose build app
docker compose run --rm app check --output /data/outputs/environment_validation.json
docker compose run --rm app python -m pip check
docker compose up -d app
docker compose ps
docker compose exec app python scripts/check_environment.py --health
```

Skip clone for an existing checkout and apply the same clean-worktree rule before
pulling. Do not use Bash `$PWD` lock-refresh commands directly in PowerShell; run
those documented maintenance commands in WSL Bash. If overriding `DATASET_DIR`, use
a valid path Docker Desktop can share, quote spaces correctly in `.env`, and inspect
`docker compose config`. Named model/cache/DB/output volumes avoid drive-letter and
UID write-mapping differences. Do not put SQLite on SMB/UNC/NFS storage.

## Diagnostics, data and recovery

```bash
docker compose run --rm app check
docker compose logs --tail=100 app
docker compose exec app id
docker compose exec app python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
docker run --rm --network none chequeguard:stage4-cpu check --skip-storage
docker build --target validation -t chequeguard:stage4-validation .
docker run --rm --network none chequeguard:stage4-validation python -m unittest discover -s tests -v
```

These commands have no shell-specific substitutions and also work in PowerShell.
For an alternate port use `APP_PORT` in `.env`; keep the container port at 8501.
Changing CPU/memory limits requires container recreation (`docker compose up -d
--force-recreate app`), while named volumes persist. Keep the same Compose project
name to reuse them. Do not run the full app/diagnostics in several containers against
a future live database at once.

To export the saved diagnostic report while the service exists:

```bash
docker compose cp app:/data/outputs/environment_validation.json ./environment_validation.json
```

The report contains environment/package/CPU metadata; keep it local unless reviewed
for publication. It is not a model-readiness certificate. Generated diagnostic JSON
and future banking data must not be added to Git. For ongoing output exports, use
the ignored `outputs/` directory described in the setup guide.

- A missing dataset directory is intentional fail-fast behaviour: create/select it
  explicitly, then retry. No dataset is generated or downloaded by setup.
- If a volume has incompatible existing ownership, inspect it and grant access only
  to the project UID 10001; do not run the server as root or recursively chmod other
  projects. Fresh named volumes are initialized with the correct ownership.
- A native illegal-instruction failure means the exact wheel/runtime is unsuitable
  on that CPU until investigated. Docker and Python-version changes do not conjure
  missing CPU instructions. Keep the failing diagnostic and stop retry loops.
- If a build/network/CDN request fails, preserve the current checkout/volumes and
  report it; no credentials belong in URLs, Dockerfiles or Git. Do not mutate the
  system Docker registry/credential settings as part of project setup.
- CUDA must report unavailable in this environment. No model checkpoint may be
  embedded in the image. Full OCR/model readiness awaits a later reviewed stage.

No successful Windows/WSL2 execution is claimed until these checks are actually run
on that target. Follow `AGENTS.md` to validate, review, commit, push and verify each
completed development task.
