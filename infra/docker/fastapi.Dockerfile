FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY deployments /app/deployments

ENV PYTHONPATH=/app/src
ENV MODEL_URI=
ENV MODEL_NAME=ham10000-vit
ENV SERVICE_PORT=8000
ENV SERVICE_NAME=medicalcare-fastapi
ENV ENVIRONMENT=dev
ENV OTEL_TRACING_ENABLED=true
ENV OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4317
ENV OTEL_EXPORTER_OTLP_INSECURE=true
ENV METRICS_ENABLED=true
ENV METRICS_PATH=/metrics
ENV PROMETHEUS_PUSHGATEWAY_URL=
ENV PROMETHEUS_PUSHGATEWAY_JOB=medicalcare-fastapi
ENV PROMETHEUS_PUSHGATEWAY_INSTANCE=
ENV LOG_LEVEL=INFO

EXPOSE 8000

CMD ["uvicorn", "serving.fastapi_app.main:app", "--host", "0.0.0.0", "--port", "8000"]
