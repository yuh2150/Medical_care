# Deployment

Muc tieu: dung lai he thong nhanh.

## Prerequisites

- Python 3.11
- Docker + Docker Compose
- Kaggle API (KAGGLE_USERNAME/KAGGLE_KEY) neu chay ingestion
- MLflow tracking uri neu muon central tracking

## Local: observability stack

```bash
docker compose -f infra/compose/observability.yaml up -d
```

## Local: Postgres (serving jobs)

```bash
docker compose -f infra/compose/postgres.yaml up -d
```

## Local: Airflow

```bash
docker compose -f airflow/docker-compose.yaml up -d
```

Truy cap Airflow: http://localhost:8080

## Local: FastAPI serving

```bash
set PYTHONPATH=src
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Env thong dung:

- MODEL_URI hoac MODEL_NAME + MODEL_ALIAS
- API_KEY / JWT_SECRET
- APP_DATABASE_URL hoac DATABASE_URL (Postgres)
- S3_ENDPOINT_URL / S3_ACCESS_KEY / S3_SECRET_KEY / S3_BUCKET
- ARTIFACTS_LOCAL_ROOT
- OTEL_EXPORTER_OTLP_ENDPOINT, METRICS_PATH

Thu tu uu tien DB URL:

- FastAPI: FASTAPI_DATABASE_URL -> APP_DATABASE_URL -> DATABASE_URL -> POSTGRES_URL
- RAG: RAG_DATABASE_URL -> APP_DATABASE_URL -> DATABASE_URL -> POSTGRES_URL

Hop dong bien moi truong dung chung:

- Database canonical: DATABASE_URL + POSTGRES_HOST/PORT/USER/PASSWORD/DB
- Storage canonical: S3_ENDPOINT_URL/S3_ACCESS_KEY/S3_SECRET_KEY/S3_BUCKET/S3_PREFIX
- Local artifacts canonical: ARTIFACTS_LOCAL_ROOT
- Alias tuong thich: APP_DATABASE_URL, APP_ARTIFACTS_ROOT, MINIO_* (fallback cho S3_*)

## Local: Celery worker

```bash
set PYTHONPATH=src
celery -A serving.batch.worker.celery_app worker -l info
```

Broker/Backend mac dinh:

- redis://localhost:6379/0 (broker)
- redis://localhost:6379/1 (backend)

## Local: Streamlit

```bash
streamlit run apps/streamlit_app.py
```

## ML pipeline

```bash
python main.py
```

Hoac pipeline MLflow tracking:

```bash
python pipeline_mlflow_tracking.py
```

## Helm / Kubernetes

- Helm chart: infra/helm/medicalcare-mlops (templates dang trống).
- KServe manifest: infra/kubernetes/kserve/ham10000-inferenceservice.yaml

## Config theo env

- deployments/dev/values.yaml
- deployments/staging/values.yaml
- deployments/prod/values.yaml
