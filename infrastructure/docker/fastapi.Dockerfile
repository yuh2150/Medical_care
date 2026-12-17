# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS dependencies
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY infrastructure/docker/requirements-cpu.txt /build/requirements-cpu.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import platform,sys; assert platform.machine() == 'x86_64' and sys.version_info[:2] == (3,12)" \
    && python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --require-hashes -r requirements-cpu.txt \
    && /opt/venv/bin/python -m pip check

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin

# The full API supports CPU serving without CUDA payloads. Training keeps its original uv.lock.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY infrastructure/docker/requirements-cpu.txt /app/requirements-cpu.txt
COPY --from=dependencies /opt/venv /opt/venv
RUN python -m pip check \
    && useradd --uid 10001 --create-home api \
    && mkdir -p /app/.cache /app/artifacts /app/logs && chown api:api /app/.cache /app/artifacts /app/logs

COPY src /app/src
COPY configs /app/configs
COPY deployments /app/deployments
RUN find /app -type f -name '*.py' -exec chmod 0644 {} +

ENV PYTHONPATH=/app:/app/src \
    HOME=/home/api \
    SERVICE_PORT=8000 \
    SERVICE_NAME=medicalcare-fastapi \
    ENVIRONMENT=staging \
    DATABASE_INIT_ON_STARTUP=false \
    MODEL_PRELOAD_ON_STARTUP=false \
    MEDICALCARE_TRAINING_ENABLED=false \
    CARE_CLINICAL_ENABLED=false \
    ASSISTANT_CLINICAL_ENABLED=false \
    MODEL_RELEASE_OPERATIONS_ENABLED=false \
    RAG_SYNTHETIC_DEMO_MODE=false \
    RAG_KNOWLEDGE_CLASSIFICATION=restricted \
    RAG_OUTBOUND_LLM_POLICY=blocked \
    AI08_SYNTHETIC_DEMO_ENABLED=false \
    OTEL_TRACING_ENABLED=false \
    METRICS_ENABLED=true \
    METRICS_PATH=/metrics \
    LOG_LEVEL=INFO
USER api
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('SERVICE_PORT','8000')+'/health/ready', timeout=3)"
CMD ["python", "-m", "medical_ai", "api", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS ci
USER root
COPY infrastructure/docker/requirements-ci-cpu.txt /app/requirements-ci-cpu.txt
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-ci-cpu.txt && python -m pip check
COPY tests /app/tests
COPY scripts /app/scripts
COPY pyproject.toml uv.lock main.py pipeline_mlflow_tracking.py dvc.yaml /app/
COPY benchmarks /app/benchmarks
COPY docs /app/docs
COPY .github /app/.github
COPY infrastructure /app/infrastructure
COPY airflow /app/airflow
COPY ai-agent /app/ai-agent
COPY integration /app/integration
RUN find /app -type f -name '*.py' -exec chmod 0644 {} + && chown -R api:api /app
USER api

# Keep runtime as the default published target; CI-only packages/tests stay in a separate stage.
FROM runtime AS final
