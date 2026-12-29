FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# Install system dependencies for HTTP healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Non-root user + OpenShift restricted-v2 compatible group-0 writable runtime directories
RUN useradd --create-home --gid 0 appuser \
    && mkdir -p /app/logs /home/appuser/.cache/huggingface \
    && chgrp -R 0 /app/logs /home/appuser/.cache \
    && chmod -R g+rwX /app/logs /home/appuser/.cache \
    && chown -R appuser:0 /app /home/appuser/.cache
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
