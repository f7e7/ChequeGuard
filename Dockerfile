FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS base

# Headless OpenCV avoids desktop/OpenGL libraries. Paddle was rejected by
# native-runtime probes on the target CPU; it is deliberately not installed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS dependencies
RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/python -m pip install --no-cache-dir --no-compile --only-binary=:all: \
        --require-hashes -r /tmp/requirements.txt \
    && /opt/venv/bin/python -m pip check

FROM base AS runtime
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/chequeguard/src \
    LANG=C.UTF-8 \
    CPU_THREADS=2 \
    CHEQUEGUARD_DEVICE=cpu \
    APP_OFFLINE=true \
    HF_HOME=/var/lib/chequeguard/models/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false \
    XDG_CACHE_HOME=/var/cache/chequeguard \
    MODEL_CACHE_ROOT=/var/lib/chequeguard/models \
    CACHE_ROOT=/var/cache/chequeguard \
    DB_ROOT=/var/lib/chequeguard/db \
    DATASET_ROOT=/data/datasets \
    OUTPUT_ROOT=/data/outputs \
    HOME=/home/chequeguard \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN groupadd --gid 10001 chequeguard \
    && useradd --uid 10001 --gid 10001 --create-home chequeguard \
    && mkdir -p /opt/chequeguard /var/lib/chequeguard/models \
        /var/lib/chequeguard/db /var/cache/chequeguard /data/datasets /data/outputs \
    && chown -R 10001:10001 /var/lib/chequeguard /var/cache/chequeguard /data /home/chequeguard \
    && dpkg-query -W > /opt/chequeguard/os-packages.txt
COPY --from=dependencies /opt/venv /opt/venv
WORKDIR /opt/chequeguard
COPY requirements.txt ./requirements.txt
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY src/ ./src/
USER 10001:10001
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-m", "chequeguard", "health"]
ENTRYPOINT ["python", "-m", "chequeguard"]
CMD ["serve"]

# Same runtime, with only standard-library unit tests added. No test packages.
FROM runtime AS validation
COPY tests/ ./tests/

# Offline dataset tooling only. The application image keeps its existing footprint.
FROM validation AS dataset-tools
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core=2.37-6 libfribidi0=1.0.8-2.1 \
    && rm -rf /var/lib/apt/lists/* \
    && /opt/venv/bin/python -c "from PIL import features; assert features.check_feature('raqm')"
USER 10001:10001
