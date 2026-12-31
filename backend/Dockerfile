# Lightweight CPU-first deployment image for StatementGuard Backend (Zero AGPL deps)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    ENABLE_DOCSHIELD=false \
    VLM_PROVIDER=none

WORKDIR /app

# Minimal runtime system libs for opencv-python-headless / pikepdf / rapidocr
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for deterministic fast installs
RUN pip install --no-cache-dir uv

COPY pyproject.toml ./
COPY app ./app
COPY scripts ./scripts

RUN uv pip install --no-cache . && python scripts/generate_presets.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
