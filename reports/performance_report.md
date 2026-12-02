# Stage 15 CPU performance

Measured on Debian 13.7 (Linux amd64, Intel Core i5-2400S, four physical
cores, AVX without AVX2/FMA, 31 GiB RAM), Docker Engine 26.1.5 and Compose
2.26.1. The QA container used a two-CPU quota, two configured math threads,
a 4 GiB memory limit and CPU-only PyTorch 2.10.0. No GPU or model download
was used. The pinned Transformers 5.10.2 stack used the existing model
cache.

## Measurement method

- **Startup:** time from running the Compose operation to the first successful
  HTTP health response, polled every 250 ms following the Compose command.
  This includes Compose and container startup but excludes image build/pull.
  It does not measure first browser-render latency or model load.
- **Analysis:** three fixed synthetic inputs, each processed by the same
  application service used by Streamlit. The CLI measures preview separately.
  The analysis timer begins before preprocessing and ends after the SQLite
  save. Stage durations include child Python startup, integrity checking,
  model load, and inference. Workers are fresh each time, while operating
  system disk cache may be warm. Times exclude browser transport/rendering.
- **Memory:** Linux maximum resident set size of the profiling process and the
  largest reaped child. Those peaks need not coincide and should not be
  added. The script also reports the cgroup memory peak where present; shared
  filesystem cache may be charged elsewhere and is not comparable to child RSS.
- **OCR:** unavailable, so no inference time or OCR-side memory measurement
  could be collected.

## Observations

- Compose first start: **5.84 s** to HTTP health. Manual restart: **4.88 s**.
  Container recreation: **5.96 s**.
- `CG-SYN-0009-v0`: 0.131 s preview; **55.643 s** analysis, including
  27.956 s CLIP and 27.614 s BLIP.
- `CG-SYN-0001-v2`: 0.061 s preview; **51.957 s** analysis, including
  24.602 s CLIP and 27.285 s BLIP.
- `CG-SYN-0003-v3`: 0.063 s preview; **52.046 s** analysis, including
  24.395 s CLIP and 27.578 s BLIP.
- Peak RSS: **80.5 MiB** for the profiling process and **1.52 GiB** for the
  largest child. Docker cgroup peak was 493.8 MiB; see the accounting caveat
  above. The runtime image reports 1.67 GB; the existing cache occupies
  approximately 2.0 GiB.
- CLIP and BLIP completed for all three inputs. All three returned
  `uncertain` with OCR unavailable. Preprocessing inside analysis
  took 39–50 ms. Fresh model stages took almost all the roughly **52 s**
  median elapsed time. Start by measuring worker reuse (including memory and
  checkpoint integrity tradeoffs) or skipping supplementary stages where
  appropriate. Hardware was held fixed; no Windows performance is claimed.

## Repeat the profile

From the repository root in Debian or WSL2 Bash, with the
[synthetic dataset](../docs/dataset_design.md) and cached weights prepared:

```bash
docker build --target runtime -t chequeguard:qa-profile .
docker run --rm --cpus=2 --memory=4g --network none \
  -e CPU_THREADS=2 \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
  --entrypoint python chequeguard:qa-profile \
  scripts/profile_local_analysis.py /data/datasets/generated/images
```

These three local observations are useful for planning but cannot establish
a latency percentile or service-level guarantee. Stage 13's research numbers
use a different setup and include warm reusable workers; see the
[research evaluation](evaluation_report.md) before comparing the two.
