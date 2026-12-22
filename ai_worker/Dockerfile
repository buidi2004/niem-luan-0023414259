# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin libgdal-dev libpq-dev gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy
ENV UV_HTTP_TIMEOUT=180

# Heavy ML/GIS layer (rarely changes)
# Install PyTorch CUDA 12.4 wheel to match host NVIDIA driver 566.07 (CUDA 12.7 / WSL2).
# (Default PyTorch cu130 wheels require a newer driver and fall back to CPU.)
COPY requirements-heavy.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    (for _try in 1 2 3; do \
        uv pip install --system --index-url https://download.pytorch.org/whl/cu124 torch && break; \
     done) && \
    python -c "import torch" && \
    uv pip install --system -r requirements-heavy.txt

# Lightweight app/queue layer
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt

COPY worker ./worker
COPY training ./training
COPY labeling ./labeling
COPY tests ./tests
ENV PYTHONPATH=/app
# cu12 for torch cu124; keep cu13 as harmless fallback if present
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cu12/lib:/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/curand/lib:${LD_LIBRARY_PATH}

CMD ["celery", "-A", "worker.celery_app", "worker", "--loglevel=info"]
