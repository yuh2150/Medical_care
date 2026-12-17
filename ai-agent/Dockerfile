# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
WORKDIR /app
COPY ai-agent/requirements.txt /app/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt \
    && pip check && useradd --uid 10001 --create-home agent
COPY src/medical_ai/care_agent /app/src/medical_ai/care_agent
COPY src/medical_ai/agents /app/src/medical_ai/agents
COPY src/medical_ai/rag/application/clinical_safety.py /app/src/medical_ai/rag/application/clinical_safety.py
COPY src/medical_ai/rag/domain/models.py /app/src/medical_ai/rag/domain/models.py
RUN mkdir -p /state && chown agent:agent /state
ENV PYTHONPATH=/app/src CARE_STATE_PATH=/state/care-agent.sqlite3 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
USER agent
EXPOSE 8010
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/api/v1/agent/health', timeout=3)"
CMD ["uvicorn", "medical_ai.care_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8010", "--workers", "1", "--no-access-log"]
