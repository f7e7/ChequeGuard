# ChequeGuard — Stage 1 environment report

Repository name: `cheque-guard`. Inspected workspace folder: `ChequeGuard` (personal host path omitted for publication).

Official academic title:

«طراحی و پیاده سازی روشهای تشخیص ناسازگاری معنایی میان متن و تصویر به کمک مدلهای چندوجهی (کاربرد آن در ثبت چک یا اسناد معتبر)(تحلیل و مقایسه)»

Inspected: 2026-12-01, approximately 13:48 Asia/Tehran. This report supersedes the earlier snapshot. Full package matrix, candidate versions, constraints and sources: [dependency compatibility](dependency_compatibility.md).

## 1. Executive decision

The verified machine has enough RAM and disk for a small **CPU-only academic prototype** using CLIP ViT-B/32, a Persian-capable multilingual CLIP text encoder, BLIP Base and conventional mobile PaddleOCR. The main risks are old-CPU binary compatibility and latency, not raw parameter storage. GPU acceleration is unavailable for this stack.

Recommend Linux amd64 Docker with standard CPython 3.11, CPU-only frameworks and persistent model caches. The installed host Python 3.13.5 can remain untouched. Modern packages have substantial Python 3.13 wheel coverage, but the complete native dependency graph has not been resolved or executed. The proposed installation is conditional; successful operation is not certified by this report.

The future Windows target should run the same Linux amd64 image under Docker Desktop/WSL2 on an eligible Windows computer. No Windows computer was accessed or inspected. Docker does not remove CPU instruction-set limitations on either platform.

## 2. Verified host inventory

| Item | Observed value |
| --- | --- |
| OS | Debian GNU/Linux 13 (trixie), Debian version 13.7 |
| Kernel | Linux `7.1.8+deb13-amd64`, x86_64 |
| glibc | GNU libc 2.41 |
| Python | `/usr/bin/python3`, CPython 3.13.5, GCC 14.2.0 build |
| CPU | Intel Core i5-2400S @ 2.50 GHz; reported maximum 3.30 GHz |
| Cores | 1 socket, 4 physical cores, 4 logical cores; affinity permits CPUs 0–3 |
| CPU cache | 6 MiB L3 |
| Present instructions | SSE4.1, SSE4.2, POPCNT, CX16, LAHF, AVX and earlier x86 features |
| Absent instructions | AVX2, FMA, F16C, AVX-512; do not target x86-64-v3 |
| RAM total | 32,734,148 KiB = approximately 31.22 GiB |
| RAM available | 21,992,652 KiB = approximately 20.97 GiB at this snapshot; fluctuates |
| Swap | Approximately 11 GiB, unused at inspection |
| GPU | PCI reports Intel second-generation Core integrated graphics, consistent with HD Graphics 2000; DRM card/render nodes exist |
| GPU memory | Shared system RAM; dedicated VRAM/allocation not numerically exposed by inspected interfaces. No usable CUDA VRAM |
| CUDA | No NVIDIA device in PCI inventory; `nvidia-smi` and `nvcc` absent from PATH; no compatible NVIDIA GPU |
| Virtualization | VT-x advertised; existing Docker Engine works. Windows SLAT/BIOS/WSL readiness not verified |
| Disk | Project is on `/dev/sda2`, mounted at `/`; 226,648,653,824 bytes total (211.08 GiB) |
| Disk available | 64,216,686,592 bytes, approximately 59.81 GiB; 72% used |
| SQLite | Host standard-library `sqlite3` imports; runtime SQLite 3.46.1 |

A `torch.cuda.is_available()` test could not be performed because torch is absent; the hardware evidence independently rules out CUDA. No exhaustive search of every private Python environment was undertaken. The listed GPU generation follows PCI identification, not an inference benchmark. System RAM must not be described as dedicated GPU memory.

## 3. Docker state and disk pressure

The daemon answered successfully; this is stronger evidence than merely finding a Docker executable.

- Client/server: Docker **26.1.5+dfsg1**, Linux amd64, API 1.45.
- containerd: 1.7.24~ds1; runc: 1.1.15+ds1.
- Compose plugin: **2.26.1-4**; Buildx reported **0.13.1+ds1**.
- Storage driver: overlay2; backing filesystem reported btrfs.
- Cgroups: v2 with systemd driver. Docker reports four CPUs and approximately 31.22 GiB host RAM. This does not establish a resource limit for a future project container.
- Existing inventory: **164 images**, 13 containers (one running), nine local volumes.
- `docker system df`: images approximately **43.9 GB**, volumes 1.343 GB, build cache 835.8 MB, container writable data 145.3 MB. These are Docker's reported accounting figures, not additional free space or guaranteed recoverable physical bytes.
- Docker marks approximately 41.98 GB of images reclaimable. **Nothing was pruned or removed.** Existing artifacts may belong to other work; no cleanup is assumed in the capacity plan.

Docker can provide a different Python/glibc userspace without changing Debian's system packages. It cannot provide AVX2/FMA or a missing CUDA GPU. No images were pulled, containers started, builds performed or engine settings changed during the audit.

## 4. Installed dependency state and inspection method

Package metadata in the inspected host interpreter reports these absent: torch, torchvision, Transformers, open-clip-torch, sentence-transformers, PaddleOCR, PaddlePaddle, opencv-python, opencv-python-headless, Pillow, NumPy, Pandas, Streamlit and huggingface-hub. That is not a claim about libraries inside unrelated existing Docker images. SQLite is already available through the standard library.

The earlier audit found the standard Hugging Face hub, PaddleX and PaddleOCR cache roots absent; no claim is made about undiscovered custom caches. There was no project implementation in the workspace at this audit's start, only the previous report. No ancestor `AGENTS.md` was found in the explicitly checked paths. `rg` is unavailable, so Python filesystem inspection was used as the fallback.

Read-only evidence: `/etc/os-release`, `uname`, `lscpu`, process affinity, `/proc/meminfo`, `free`, `df`, `lspci`, DRM device inspection, executable lookup, `getconf`, Python package metadata, SQLite import, Docker version/info/system-df and Compose version. Official documentation, PyPI JSON and CPU-index listings supplied dependency evidence. No package binaries or model files were acquired, and native ML execution was not possible with the inspected packages absent.

## 5. Model size and CPU/GPU feasibility

The following parameter and resource figures are planning estimates, not measured process peaks. Use one framework weight representation, batch one and FP32. Runtime overhead, input sizes and package versions affect actual memory.

| Model/stage | Recommended size | Approximate weights | Initial process-RAM allowance | CPU verdict | GPU verdict here |
| --- | --- | --- | --- | --- | --- |
| Standard CLIP | ViT-B/32, `openai/clip-vit-base-patch32` | ~151M parameters; ~0.60 GB FP32 | 1–3 GiB | Plausible; native runtime test pending | No supported route established |
| Multilingual CLIP | `sentence-transformers/clip-ViT-B-32-multilingual-v1` plus matching CLIP image tower | ~135M multilingual text parameters, ~0.54 GB additional FP32 | 2–4 GiB for paired stack | Plausible; Persian checkpoint supported; runtime pending | No supported route established |
| BLIP | `Salesforce/blip-image-captioning-base` | ~247M parameters; ~990 MB PyTorch checkpoint | 2–5 GiB | Fits RAM; likely slowest semantic stage | No supported route established |
| Persian OCR | PP-OCRv5 mobile detector + `arabic_PP-OCRv5_mobile_rec` | Recognizer parameters file ~7.92 MB; detector ~4.69 MB; reserve 0.1–0.3 GiB for OCR artifacts | 0.5–2 GiB initially; large scans may exceed it | Conditional on Paddle/backend checks | No supported route established |

The multilingual checkpoint is a text encoder aligned to CLIP image vectors, not a replacement image tower. Follow its documented `sentence-transformers/clip-ViT-B-32` pairing; reuse an underlying OpenAI tower only after verifying preprocessing and embedding equivalence. Avoid duplicate towers in memory. Persian is explicitly included in the checkpoint language list. Sources: [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32), [multilingual pairing/languages](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), [BLIP weight listing](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/main), [Persian OCR model listing](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html).

Use sequential inference, one worker and initially two CPU threads; compare two versus four later. BLIP can use short deterministic greedy decoding, such as a 32-token cap. Do not assume FP16/BF16 or INT8 improves this CPU. Avoid real-time promises: neither warm latency nor throughput was measured. Integrated HD Graphics 2000 supplies no verified acceleration path for the selected frameworks; CUDA tooling would not change that.

## 6. RAM and storage budget

Approximately 21 GiB was available during inspection. Single-stage inference should fit comfortably if the runtime is compatible. Keep an initial combined process target below 8–12 GiB, reserve room for Debian and the desktop, bound input image/crop sizes, and avoid multiple model-loading workers. Release stage models or use short-lived local stage processes if native memory retention becomes an issue. Swap is not an inference optimization.

Initial additional disk budget, all estimates:

- CPU-only unpacked Docker image and libraries: **4–8 GiB**. PaddleX and full contrib OpenCV can enlarge it.
- Shared model artifacts/tokenizers/configuration: **3–4 GiB**.
- Build layers, temporary package downloads and cache headroom: **4–8 GiB**.
- Small initial dataset, retained crops, logs and outputs: **5–10 GiB**, depending on actual sample size.

Reserve roughly **20–30 GiB** for the first working setup and keep at least **15 GiB** free for the OS and temporary operations. With about 59.81 GiB available this is plausible, but existing Docker storage and unknown dataset growth require monitoring. Compressed registry transfer size is not unpacked image size. Multiple images, duplicated model formats and copied datasets can consume the margin quickly. These figures assume CPU artifacts and no full training checkpoints.

Cache models once in persistent volumes outside the image. Pin revisions and required file formats; avoid downloading both TensorFlow and PyTorch weights or redundant ONNX exports. Set a shared `HF_HOME`; use explicit Paddle model paths, local-only loading and offline mode after initial acquisition. Missing artifacts should fail clearly. No download-speed or model-CDN availability measurement was performed.

## 7. Supported configurations versus risk

- **Verified now:** Debian amd64 host, Python 3.13 interpreter, available RAM/disk, AVX present and AVX2/FMA absent, working Docker daemon, SQLite import.
- **Documented candidate:** CPython 3.11 in Linux amd64/glibc Docker; CPU torch/vision matching pair; Paddle CPU AVX prerequisite; Persian OCR language/model support. Package and wheel metadata are detailed in the companion report.
- **Not yet verified:** joint dependency resolution; exact wheel imports and CPU kernels; Paddle OCR inference on this processor; model accuracy/latency; actual image size; Windows/WSL deployment.
- **Outside the proposed configuration:** CUDA, AVX2/FMA-only extensions, x86-64-v3 base binaries, remote inference, pretrained-model replacements by generative LLMs, and assuming Windows 11 officially supports this CPU.

Paddle's documented AVX requirement is met; AVX2 absence alone is not grounds to declare it impossible. The greatest remaining risk is an accelerated/native library path whose real requirements exceed the packaging metadata. A Docker container will encounter the same unsupported instructions. NumPy/OpenCV runtime dispatch is different from their required baseline; inspect the actual build after installation rather than treating all SIMD kernels as mandatory.

## 8. Recommended execution and installation workflow after review

1. Use a digest-pinned Python 3.11 slim Bookworm Linux amd64 image. Leave host Python unchanged. The container's glibc and Python determine its wheel eligibility.
2. Resolve and lock a complete CPU-only graph using the candidate versions and conflicts in the companion report. In particular retain the PaddleX-required single contrib OpenCV distribution, rather than installing headless OpenCV alongside it. Do not create a final lockfile from untested top-level pins alone.
3. Verify native imports and primitive operations before acquiring model weights. Prioritize torch/vision, NumPy/BLAS, OpenCV, Paddle and Streamlit's transitive PyArrow dependency. Run Paddle's runtime self-check and plain CPU path before enabling acceleration. No compilation or installation belongs to this audit stage.
4. Acquire pinned pretrained artifacts once, cache persistently, then check offline execution. No external inference server is needed. Use a local CLI/Streamlit process and SQLite, not a distributed deployment.
5. Process OCR into structured fields with original text, bounding boxes and confidence; normalize Persian digits/characters and compare fields using deterministic Python. CLIP/BLIP provide separate contextual evidence. Keep low-confidence cases uncertain rather than turning a similarity score into a financial verdict.
6. Test logic with OCR/caption/embedding fixtures. Integration/model tests must be opt-in and use only already-cached weights. Cache inference results by document hash, preprocessing options and model revision.
7. Verify the same Linux image separately under an eligible Windows Docker Desktop/WSL2 installation. Check WSL RAM/disk limits, Linux filesystem volumes and CPU flags. Windows native Python is irrelevant to the container.

## 9. Persian semantics and optional fine-tuning

Normalize Persian/Arabic-Indic digits and Arabic/Persian yeh/kaf with field-specific rules, preserving original strings. Use integer amounts with explicit rial/toman units and apply 1 toman = 10 rials only with established units. Preserve leading zeros in identifiers. Parse Solar Hijri dates with tested calendar-aware validation; never compare Jalali and Gregorian strings directly. Handle missing units, ambiguous dates, handwriting and uncertain OCR with review outcomes.

CLIP is insensitive to some small text changes and BLIP captions can be inaccurate; neither replaces OCR for exact amounts, dates or identifiers. Persian checkpoint coverage does not demonstrate cheque accuracy. Evaluate on representative local documents and keep exact mismatches separate from semantic similarity.

No training from scratch is proposed. Full CLIP/BLIP fine-tuning is a poor practical fit for the four-core CPU, even though inference fits RAM. If dataset quality later justifies adaptation, first calibrate thresholds or train a very small head on cached frozen embeddings. Consider adapters/OCR adaptation only after a timed local pilot and labelled-data review; no remote GPU is assumed.

## 10. Stop point

Only `docs/environment_report.md` and `docs/dependency_compatibility.md` were written in Stage 1. No application code, Dockerfile, requirements/lockfile, virtual environment, package installation, model download, container image pull, system Python change or Docker cleanup was performed. The next step is review of these reports, not installation.
