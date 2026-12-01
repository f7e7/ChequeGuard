# ChequeGuard — dependency compatibility audit

Stage 4 follow-up: [actual Docker setup/results](docker_setup.md) supersede the
installation candidates below. PaddlePaddle 3.3.0 and 3.0.0 raised SIGILL on the
target CPU and are excluded with PaddleOCR/PaddleX; the runtime uses headless OpenCV.
This document preserves the original pre-installation audit and its evidence limits.

Repository name: `cheque-guard` (the current workspace directory is `ChequeGuard`; no Git repository configuration was found or created).

Official academic title:

«طراحی و پیاده سازی روشهای تشخیص ناسازگاری معنایی میان متن و تصویر به کمک مدلهای چندوجهی (کاربرد آن در ثبت چک یا اسناد معتبر)(تحلیل و مقایسه)»

Audit date: 2026-12-01, Asia/Tehran. Companion: [environment report](environment_report.md).

## 1. Scope and meaning of compatibility

This is a pre-installation audit of the actual Debian host, upstream documentation, package metadata, and published wheel listings. Only documentation and metadata were retrieved; no distributions, model weights, or container images were downloaded. Nothing was installed or imported from a newly acquired package. No dependency resolver was run and no native ML kernel was executed.

Four distinct questions must remain separate:

1. Does a release declare support for the interpreter?
2. Is an appropriate Linux amd64 wheel published, with a compatible Python ABI and glibc floor?
3. Can the complete dependency graph resolve together?
4. Do imports and the required operations execute correctly on this AVX-only CPU?

A positive answer to the first two does not establish the latter two. `manylinux` and `x86_64` tags describe platform compatibility, not a guarantee of AVX2-free execution throughout every bundled library. Documentation for a generic Linux/x86 CPU is not certification of an i5-2400S on Debian 13. Below, **candidate** means documented/metadata-compatible enough to test later, not validated or approved for deployment.

## 2. Recommended Python and platform

Use standard, GIL-enabled **CPython 3.11**, at its then-current maintained security patch, in a pinned `python:3.11-slim-bookworm` Linux amd64 image. Pin an actual image digest when implementation is authorized; the tag/digest was not pulled or tested here. Bookworm's glibc 2.36 is above the 2.28 floor of the proposed PyTorch wheels. Use glibc images, not Alpine/musl. The host's Python 3.13.5 need not change and does not determine the container's Python version.

Python 3.11 is recommended for the wider choice of older NumPy/native-extension fallbacks and mature OCR dependencies, **not because Python 3.13 is universally unsupported**. Python 3.12 is also reasonable, but offers fewer legacy fallbacks than 3.11. Python 3.13 can be investigated later with NumPy 2.1+ and all transitive binary wheels verified. Do not mix regular `cp313` and free-threaded `cp313t` builds.

## 3. Dependency compatibility table

Versions are a reproducible candidate set selected from published releases, not claims that they are the latest, security-cleared, jointly resolved, or runtime-tested. Sources link directly to the audited release metadata; the official CPU index is required for PyTorch rather than its CUDA-bearing PyPI distribution.

| Dependency | Candidate version / distribution | Python 3.13 evidence | AVX-only CPU assessment and important requirements |
| --- | --- | --- | --- |
| Python | CPython 3.11, maintained patch | Host 3.13.5 already executes successfully | Standard amd64 interpreter is viable. Container interpreter still needs an eventual smoke test. |
| PyTorch CPU | `torch==2.10.0+cpu`, official CPU index | Published cp313 Linux amd64 CPU wheel; upstream 2.10 line supports 3.13 | Conditional. ATen contains DEFAULT dispatch, but third-party kernels/BLAS and every required operation are not certified on this CPU. Use eager FP32; avoid AVX2-dependent extensions and quantization backends. [Metadata](https://pypi.org/pypi/torch/2.10.0/json), [CPU wheel index](https://download.pytorch.org/whl/cpu/torch/) |
| torchvision | `torchvision==0.25.0+cpu`, same CPU index | cp313 Linux amd64 CPU wheel; official pairing supports Python 3.10–3.14 | Must match torch 2.10.0 and CPU build. Native operators and image decoding require checks. [Metadata](https://pypi.org/pypi/torchvision/0.25.0/json), [CPU index](https://download.pytorch.org/whl/cpu/torchvision/) |
| Transformers | `4.57.6` | Metadata allows >=3.9; universal Python wheel. This is eligibility, not proof of all 3.13 backend paths | Wrapper has no independent AVX2 requirement; depends on PyTorch, tokenizers, safetensors, NumPy. Stay within this audited 4.x API family for the initial candidate. [Metadata](https://pypi.org/pypi/transformers/4.57.6/json) |
| OpenCLIP | `open-clip-torch==3.2.0` | Metadata allows >=3.9; universal wheel; no separate 3.13 hardware certification found | Requires torch >=2.0, torchvision, timm >=1.0.17, hub, safetensors. No independent wrapper-level ISA requirement. It is an alternative CLIP loader; avoid loading another duplicate CLIP tower. [Metadata](https://pypi.org/pypi/open-clip-torch/3.2.0/json) |
| sentence-transformers | `5.2.0` | Metadata allows >=3.10; universal wheel | CPU viability follows torch, SciPy and scikit-learn. Requires Transformers >=4.41,<6. Persian multilingual CLIP checkpoint support is separate from framework compatibility. [Metadata](https://pypi.org/pypi/sentence-transformers/5.2.0/json) |
| PaddleOCR | `3.3.2`, conventional OCR only | Package metadata allows >=3.8; universal wheel. Complete PaddleX graph and 3.13 OCR execution not verified | Conditional/highest-risk path. Requires `paddlex[ocr-core]>=3.3,<3.4`; runtime engine installed separately. Persian recognizer is documented. Avoid VL/chat/all extras. [Metadata](https://pypi.org/pypi/paddleocr/3.3.2/json) |
| PaddlePaddle | CPU `paddlepaddle==3.3.0` | Official Linux prerequisites list 3.9–3.13; cp313 Linux amd64 wheel exists; `Requires-Python` is unset in this release's JSON | Meets documented AVX prerequisite. No AVX2 requirement stated in cited install guidance; that does not prove all kernels work. Local import, `run_check`, plain CPU inference, then oneDNN tests remain mandatory. [Metadata](https://pypi.org/pypi/paddlepaddle/3.3.0/json) |
| OpenCV | With audited OCR graph: `opencv-contrib-python==4.10.0.84`; outside it, headless `4.11.0.86` is an alternative | `cp37-abi3` manylinux amd64 wheels are ABI-eligible for standard 3.13; NumPy and actual extension import still matter | SIMD baseline and dispatch differ. No blanket AVX2-only requirement established; exact wheel untested. Install exactly one cv2 distribution. OCR graph pins contrib, so headless cannot simply be substituted. [Contrib metadata](https://pypi.org/pypi/opencv-contrib-python/4.10.0.84/json), [headless metadata](https://pypi.org/pypi/opencv-python-headless/4.11.0.86/json) |
| Pillow | `12.1.0` | >=3.10 and cp313 Linux amd64 wheels | Standard Pillow is the candidate; do not substitute a custom SIMD build. Check decoding/encoding used by the project. Streamlit candidate requires Pillow <13. [Metadata](https://pypi.org/pypi/Pillow/12.1.0/json) |
| NumPy | `2.2.6`; optional 3.11-only fallback `1.26.4` if required by native extensions | 2.2.6 has cp313 wheels. 1.26.4 has no cp313 wheels and is not a supported Python 3.13 strategy | NumPy has baseline and runtime dispatch, not a universal AVX2 minimum. BLAS wheel and extension ABI need verification. Do not infer safety from a build containing AVX2 code. [2.2.6 metadata](https://pypi.org/pypi/numpy/2.2.6/json), [1.26.4 metadata](https://pypi.org/pypi/numpy/1.26.4/json) |
| Pandas | `2.3.3` | cp313 amd64 wheel; >=3.9; on 3.13 requires NumPy >=1.26, but actual available NumPy must support 3.13 | CPU candidate; native NumPy compatibility matters. Pin <3 for the selected Streamlit. Store exact monetary values as integer rials, avoiding float conversion in nullable columns. [Metadata](https://pypi.org/pypi/pandas/2.3.3/json) |
| Streamlit | `1.52.2` | >=3.10; universal wheel; PyArrow transitive wheels must also match | Wrapper is viable, but mandatory `pyarrow>=7` introduces another native CPU compatibility gate. Cache one set of models, avoid rerun/repeated-process loading. [Metadata](https://pypi.org/pypi/streamlit/1.52.2/json) |
| SQLite | Python standard library `sqlite3` | Successfully imported in host Python 3.13; linked SQLite 3.46.1 | No extra PyPI package needed. Container-linked SQLite version must be recorded later. UTF-8 supported; no built-in Solar Hijri arithmetic or Persian field normalization. [Python documentation](https://docs.python.org/3/library/sqlite3.html) |
| Hugging Face downloads | `huggingface-hub==0.36.2` | >=3.8, universal wheel; its native Xet helper needs its own wheel checks | Downloads/tokenization need no GPU. hub <1 matches selected Transformers; network/cache/backend issues remain independent of model inference. [Metadata](https://pypi.org/pypi/huggingface-hub/0.36.2/json) |

## 4. Native CPU requirements: conclusions and limits

The host supports SSE4.1, SSE4.2, POPCNT, CX16, LAHF and AVX; it lacks AVX2, FMA, F16C and AVX-512. It is unsuitable for an x86-64-v3/Haswell baseline. An image or wheel name containing `amd64` does not identify its precise ISA baseline. Containerization and WSL2 preserve CPU limitations and cannot create AVX2 or FMA.

### PyTorch and torchvision

The [official version matrix](https://github.com/pytorch/vision#installation) pairs torch 2.10 with torchvision 0.25. The [official installation instructions](https://pytorch.org/get-started/previous-versions/) list their CPU-index installation. This audit directly checked CPU index entries for standard cp311 and cp313 manylinux_2_28 x86_64 wheels without downloading them.

[ATen 2.10 CPU dispatch source](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/DispatchStub.cpp) tests CPU features and has a DEFAULT fallback. This supports a plausible non-AVX2 eager path; it is **not a blanket guarantee for the wheel or bundled oneDNN/MKL/FBGEMM/XNNPACK**. No exact Sandy Bridge certification was found. Consequently PyTorch is conditional, not categorically unsupported and not verified compatible. Start with ordinary FP32 tensor, matrix multiplication, convolution, layer-normalization and model operations. Avoid `torch.compile`, external optimized kernels, FP16/BF16 assumptions and AVX2-based INT8 as the baseline. A dispatch override cannot repair a library compiled with an unsupported unconditional baseline; never force AVX2.

Do not install arbitrary `torch` from default PyPI: its Linux metadata includes substantial CUDA dependencies. Select CPU torch and torchvision together from the official CPU index, constrain later installs so they cannot replace them, and verify native torchvision operators. Missing `torchvision::nms` may indicate mismatched builds, not missing CPU instructions.

### NumPy and OpenCV

NumPy distinguishes required baseline features from optional runtime-dispatched features: unsupported dispatch paths should be skipped. See [CPU build options](https://numpy.org/doc/2.2/reference/simd/build-options.html) and the [2.2.6 build defaults](https://github.com/numpy/numpy/blob/v2.2.6/meson.options). The latter uses `min` baseline and a broader dispatch set; those source defaults alone do not prove the exact packaged BLAS configuration. [NumPy 2.1 release notes](https://numpy.org/doc/2.1/release/2.1.0-notes.html) document Python 3.13 support. NumPy 1.26 is a possible fallback under 3.11, not under 3.13. Do not assume downgrading Python removes CPU constraints.

OpenCV also separates [baseline from runtime dispatch](https://github.com/opencv/opencv/wiki/CPU-optimizations-build-options). A wheel may contain AVX2 kernels without requiring AVX2 for every call. Inspect `cv2.getBuildInformation()` and run resize, color conversion, thresholding, and required contour functions later. SIMD-disable options affect dispatched paths only; they cannot lower a compiled baseline. The [packaging project](https://github.com/opencv/opencv-python#installation-and-usage) says to select only one of its distributions because they share `cv2`.

### PaddlePaddle and Persian OCR

The [official CPU installation prerequisites](https://raw.githubusercontent.com/PaddlePaddle/docs/develop/docs/install/pip/linux-pip_en.md) list Python 3.9–3.13, recommend CPU Paddle when NVIDIA hardware is absent, and describe default AVX/MKL packages with no supported no-AVX distribution. **The host meets the documented AVX requirement.** Missing AVX2 alone does not establish that Paddle is unsupported. Equally, a published wheel does not prove this complete OCR workload is safe.

Use CPU device explicitly, ordinary FP32, two threads initially, and conservative plain Paddle inference. The selected API's documented `enable_mkldnn=False` can disable the accelerated inference path for a first test; compare acceleration only after basic execution succeeds. It does not repair import-time ISA failures. Consult [official inference settings](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html) for the exact release API. Do not claim that disabling oneDNN always fixes old-CPU errors.

Persian `fa` is listed in the [official multilingual OCR documentation](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html). Use a mobile detector and `arabic_PP-OCRv5_mobile_rec`, preserving its dictionary and preprocessing. Language support is documented; printed/handwritten cheque accuracy is unverified. First gates after authorization: engine import, `paddle.utils.run_check()`, representative primitive operations, then an explicitly cached Persian crop. Debian-specific packaging and this exact CPU remain unverified. Do not silently substitute another OCR framework or use PaddleOCR-VL.

## 5. Candidate dependency constraints and concrete conflicts

The table is not an installable lockfile. A full graph with wheel hashes still needs resolution inside the chosen container after review. Known top-level constraints have a plausible intersection:

- torch 2.10.0 pairs with torchvision 0.25.0; choose both CPU local-version builds. OpenCLIP 3.2.0 requires torch >=2 and timm >=1.0.17; `timm==1.0.22` is a metadata-compatible candidate.
- sentence-transformers 5.2.0 requires Transformers >=4.41,<6. Transformers 4.57.6 requires hub >=0.34,<1, tokenizers >=0.22,<=0.23.0, safetensors >=0.4.3. Candidate pins: hub 0.36.2, tokenizers 0.22.2, safetensors 0.6.2. Standard ABI-compatible Linux wheels were found for tokenizers and safetensors; no runtime validation occurred.
- PaddleOCR 3.3.2 requires PaddleX >=3.3,<3.4. Candidate `paddlex==3.3.11` has base NumPy >=1.24, Pandas >=1.3, Pydantic >=2, and **PyYAML==6.0.2**. Its OCR extra explicitly pins **opencv-contrib-python==4.10.0.84**, plus imagesize, pyclipper, pypdfium2, python-bidi and shapely. These native dependencies also need matching wheels and smoke tests. [Exact PaddleX metadata](https://pypi.org/pypi/paddlex/3.3.11/json).
- Do not add opencv-python-headless alongside PaddleX's contrib package. In a single environment, retain one pinned contrib distribution and install only required Linux shared libraries. A headless-only distribution would require a separately audited dependency change, not a drop-in pip replacement. Separate local OCR and semantic processes/environments are a fallback if actual graph or native-library conflicts arise; do not introduce a remote service by default.
- NumPy 2.2.6 satisfies inspected top-level lower bounds, but metadata alone does not detect extensions built against the NumPy 1.x ABI. A NumPy 2 import error requires a compatible extension or an explicitly re-audited NumPy 1.26/3.11 fallback, not arbitrary package upgrades. Newer OpenCV lines may require NumPy >=2; that can rule out a legacy fallback.
- Streamlit 1.52.2 requires NumPy >=1.23,<3, Pandas >=1.4,<3, Pillow >=7.1,<13, and protobuf >=3.20,<7. Those intersect the selected NumPy/Pandas/Pillow versions and Paddle's protobuf >=3.20.2. Lock a specific protobuf within the shared range only after transitive resolution.
- sentence-transformers pulls SciPy/scikit-learn. `scipy==1.15.3` (NumPy >=1.23.5,<2.5) and `scikit-learn==1.6.1` have cp311/cp313 Linux wheels and satisfy the inspected constraints. [SciPy metadata](https://pypi.org/pypi/scipy/1.15.3/json), [scikit-learn metadata](https://pypi.org/pypi/scikit-learn/1.6.1/json). Their BLAS/OpenMP behavior still needs checking.
- Streamlit's mandatory PyArrow dependency must not be overlooked. `pyarrow==20.0.0` has cp311/cp313 Linux wheels. Arrow 20 source defaults to SSE4.2 baseline with runtime SIMD dispatch; this CPU has SSE4.2. That supports a candidate, not an exact-wheel certification. [Wheel metadata](https://pypi.org/pypi/pyarrow/20.0.0/json), [versioned build options](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/cmake_modules/DefineOptions.cmake). Keep the eventual UI test separate from the model test.
- hub 0.36.2 pulls `hf-xet>=1.1.3,<2` on this architecture. A normal ABI-compatible native Xet wheel must be checked, not just free-threaded wheels. `HF_HUB_DISABLE_XET=1` is a documented transport fallback if needed; it disables using Xet, not the package dependency or all download-network requirements. Lock the helper version after testing rather than asserting its CPU safety here.

These candidate versions are intentionally bounded for reproducibility. Recheck maintained patch releases and security notices before converting them into an installation lock. Do not assume an old release is safer for an old CPU. Do not use blanket `[all]`, serving, audio, training, or GPU extras.

## 6. Docker and Windows compatibility

The target artifact should be **one Linux amd64/glibc CPU image**, reused on Debian Docker Engine and Windows Docker Desktop's Linux-container WSL2 backend. The Windows host does not need native Windows wheels or the same host Python. Docker on this Debian host is verified; the Windows configuration has not been inspected and cannot be certified from this machine.

The [Docker Desktop Windows requirements](https://docs.docker.com/desktop/setup/install/windows-install/) specify WSL >=2.1.5, 64-bit CPU with SLAT, virtualization enabled, at least 8 GB RAM, and an eligible Windows edition/build within Microsoft's support lifecycle. The documented examples include Windows 10 22H2/build 19045 and Windows 11 23H2/build 22631 or later, but **a listed build is not permission to use an OS outside its servicing lifecycle**. Recheck the intended Windows machine at deployment. The Sandy Bridge CPU must not be assumed officially supported by Windows 11 merely because it supports virtualization. No Windows host, WSL version, SLAT configuration, or Windows 11 CPU eligibility was verified here.

Use Linux amd64 rather than Windows containers; Windows ARM64 is outside the verified wheel target and would need its own audit. Store model caches and SQLite data in named volumes or the WSL Linux filesystem. Prefer the WSL filesystem over `/mnt/c` for intensive file operations, following [Docker's WSL best practices](https://docs.docker.com/desktop/features/wsl/best-practices). Check Docker/WSL RAM and disk allocation explicitly; an 8 GB Docker minimum is not a recommended budget for this entire stack. Start with 8–12 GiB available to the sequential workload and adjust from measurements. Docker and WSL2 do not supply unsupported instructions or a CUDA GPU.

## 7. Image size, downloads and installation strategy

Plan approximately 4–8 GiB for an unpacked CPU image with both frameworks, OCR dependencies and UI; this is an estimate, not a measured image size. Retaining full contrib OpenCV and PaddleX dependencies increases it. Leave 4–8 GiB extra for builds, wheel caches and temporary layers; avoid CUDA base images and default CUDA PyTorch packages. Model artifacts should occupy a separate persistent cache (reserve 3–4 GiB), not be embedded repeatedly in layers. See the environment report for the total 20–30 GiB initial budget.

After review, use this order:

1. Pin a Python 3.11/glibc Linux amd64 image digest. Inspect the base interpreter and CPU flags inside it. Select only required system shared libraries, CA certificates and fonts; actual requirements depend on the resolved OpenCV/PDF wheels. Avoid compilers in the runtime image.
2. Resolve a fully constrained dependency graph inside that target platform, selecting wheels only for native packages so an absent wheel fails clearly instead of triggering a long source build. Install torch/vision CPU artifacts from the trusted dedicated index and other packages from their intended indexes without allowing replacement. Lock all transitive versions, hashes, and index provenance; run the resolver consistency check after installation. No such resolution or installation was done in this audit.
3. Smoke-test native imports independently: NumPy/BLAS, Pillow, cv2, torch/vision, Paddle, SciPy/scikit-learn, PyArrow, then wrappers and UI. Record exact versions, wheel builds, CPU features, and peak RSS. Separate an illegal-instruction crash from ABI, shared-library, or operator-mismatch failures. Only consider a source build if no maintained binary path works and its cost is explicitly justified.
4. Only after runtime success, acquire pinned CLIP/BLIP and Persian OCR artifacts once on this computer. Use one persistent `HF_HOME`, explicit Paddle model paths, pinned revisions and selected formats. Never download all alternate framework formats unnecessarily.
5. Verify the cache completely, then use offline/local-only loading and clear missing-artifact errors. Initial registry/PyPI/Hugging Face/Paddle access can fail because of connectivity, certificate, registry-mirror or CDN restrictions. No model-CDN or large artifact transfer was tested. Do not embed access tokens in image layers.
6. Run inference sequentially with batch one, one worker and two threads initially; benchmark two versus four threads later. Keep tests model-free by injecting fixtures. Make real-model tests explicit opt-in checks against existing caches. Do not automatically download models on test collection or Streamlit reruns.
7. On an eligible Windows host, verify the same image, CPU flags, volume permissions, SQLite persistence and available WSL resources. Runtime success on Debian alone does not certify Windows/WSL deployment.

Cache/offline behavior is documented in [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) and [environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables). PostgreSQL, Redis, Kubernetes, external inference servers and training infrastructure are unnecessary for this stage.

## 8. Audit verdict

**Proceed only as a conditional CPU-first installation candidate after report review.** Python 3.13 support exists at the package/wheel level across much of the stack, including Paddle; the recommendation for container Python 3.11 is about reducing integration risk. No evidence justifies declaring every PyTorch or Paddle CPU wheel AVX2-only, and no evidence justifies guaranteeing them on this CPU without execution.

Outstanding gates are the complete transitive resolution, exact native-wheel CPU/ABI behavior (especially Paddle), acceptable local latency, Persian cheque accuracy, and the uninspected Windows platform. CUDA, AVX2/FMA-only binaries, x86-64-v3 baselines, unvalidated accelerated INT8 paths and an assumed supported Windows 11 installation on this old CPU are outside the recommended configuration.

Stage 1 stops with these reports. No application, Dockerfile, requirements file, lockfile, environment, package installation, model acquisition or system-wide Python modification was made.
