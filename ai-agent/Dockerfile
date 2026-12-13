FROM python:3.12-slim
WORKDIR /app
COPY ai-agent/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && useradd --uid 10001 --create-home agent
COPY src/medical_ai/care_agent /app/src/medical_ai/care_agent
COPY src/medical_ai/agents /app/src/medical_ai/agents
COPY src/medical_ai/rag/application/clinical_safety.py /app/src/medical_ai/rag/application/clinical_safety.py
COPY src/medical_ai/rag/domain/models.py /app/src/medical_ai/rag/domain/models.py
RUN mkdir -p /state && chown agent:agent /state
ENV PYTHONPATH=/app/src CARE_STATE_PATH=/state/care-agent.sqlite3
USER agent
EXPOSE 8010
CMD ["uvicorn", "medical_ai.care_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8010", "--workers", "1", "--no-access-log"]
