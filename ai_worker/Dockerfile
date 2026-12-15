# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin libgdal-dev libpq-dev gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy

# Heavy ML/GIS layer (rarely changes)
COPY requirements-heavy.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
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
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/curand/lib:${LD_LIBRARY_PATH}

CMD ["celery", "-A", "worker.celery_app", "worker", "--loglevel=info"]
