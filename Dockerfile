# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only torch wheel first (from the PyTorch CPU index) so pip never pulls CUDA.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY artifacts/model.pt artifacts/metrics.json ./artifacts/

RUN useradd --create-home --uid 10001 app
USER app

ENV VISION_MODEL_PATH=/app/artifacts/model.pt \
    VISION_METRICS_PATH=/app/artifacts/metrics.json \
    VISION_NUM_THREADS=2

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz').status != 200)"

CMD ["uvicorn", "vision_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
