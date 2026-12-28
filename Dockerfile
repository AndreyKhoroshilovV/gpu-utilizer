# syntax=docker/dockerfile:1
# Choose api, cuda12 or pytorch with e.g. docker build --build-arg VARIANT=api .
ARG VARIANT=cuda12
FROM ghcr.io/astral-sh/uv:0.9.2 AS uv

FROM python:3.11-slim-bookworm AS api-base
ENV API_ONLY=true

# The locked Linux PyTorch wheels bring their own CUDA libraries.
FROM python:3.11-slim-bookworm AS pytorch-base
ARG EXTRA=pytorch
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# CuPy's runtime compiler needs headers matching the NVRTC version.
FROM nvidia/cuda:12.9.1-runtime-ubuntu22.04 AS cuda12-base
ARG EXTRA=cuda
ENV CUDA_PATH=/usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-cudart-dev-12-9 cuda-nvrtc-12-9 \
    && rm -rf /var/lib/apt/lists/*

FROM ${VARIANT}-base AS service
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=hardlink \
    UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PROJECT_ENVIRONMENT=/opt/venv
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*

# Cache the locked dependencies independently of handler and server code.
WORKDIR /build
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv sync --frozen --no-dev --no-install-project ${EXTRA:+--extra "$EXTRA"}
COPY PYPI.md LICENSE ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=bind,source=gpu_utilizer,target=/build/gpu_utilizer \
    uv sync --locked --no-dev --no-editable ${EXTRA:+--extra "$EXTRA"}

WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    ARTIFACT_ROOT=/app/artifacts \
    HOST=0.0.0.0 \
    GRPC_HOST=0.0.0.0
RUN useradd -m -u 1000 gpu_user && install -d -o gpu_user -g gpu_user /app/artifacts
USER gpu_user

EXPOSE 8000 50051

HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["python", "-m", "gpu_utilizer.cli", "serve"]
