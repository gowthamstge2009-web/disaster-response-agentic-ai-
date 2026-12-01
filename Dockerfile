# Lightweight multi-architecture (amd64 / arm64 for Jetson & Raspberry Pi) edge container
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DISASTER_LOG_LEVEL=INFO

# Minimal OS libraries required by opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root runtime user for security
RUN useradd --create-home --shell /bin/bash --uid 10001 appuser
WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install --no-deps . \
    && mkdir -p /app/data /app/outputs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

# Default: generate sample data, run assessment in lite/standard mode, and serve read-only viewer
ENTRYPOINT ["disaster-assess"]
CMD ["--config", "configs/default.yaml", "--data-dir", "data/sample", "--output-dir", "outputs/sample", "--profile"]
