# CPU-only production container for RoadSense AI FastAPI backend
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ROADSENSE_STORAGE_DIR=/data \
    ROADSENSE_DB_PATH=/data/roadsense.db \
    ROADSENSE_MODELS_DIR=/app/models \
    ROADSENSE_MAX_UPLOAD_MB=30

WORKDIR /app

# Runtime libs needed by OpenCV headless & video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-cloud.txt /app/backend/requirements-cloud.txt
RUN pip install --upgrade pip && \
    pip install -r /app/backend/requirements-cloud.txt

COPY backend/ /app/backend/
COPY scripts/download_model.py /app/scripts/download_model.py

# Pre-download and SHA-256/class verify road-damage weights into image (avoids slow cold starts)
RUN mkdir -p /app/models /data && python /app/scripts/download_model.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/health')" || exit 1

# Single worker (--workers 1) is required for SQLite volume safety and ~640MB peak RAM budget
CMD ["sh", "-c", "uvicorn main:app --app-dir /app/backend --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --log-level info"]
