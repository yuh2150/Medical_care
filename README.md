![alt text](.\img\image.png)

# MedicalCare MLOps System

He thong MLOps cho HAM10000 (skin lesion classification) gom ML pipeline, model registry, serving, va observability.

## Architecture

Xem mo ta chi tiet va so do:

- docs/architecture.md

## End-to-end flow (tom tat)

data ingestion -> validation -> transformation -> training -> evaluation -> registry -> serving -> monitoring

## Services

- FastAPI (serving + batch jobs)
- Airflow (orchestration)
- MLflow (tracking + registry)
- Celery + Redis (batch inference)
- Streamlit (demo UI)
- Prometheus/Grafana/Loki/Tempo (observability)

## Folder structure

```
airflow/              # Airflow DAG + docker-compose
apps/                 # Streamlit app
artifacts/            # Pipeline outputs (data, reports, models)
configs/              # config.yaml, params.yaml
deployments/          # values.yaml theo env
docs/                 # System docs
infra/                # compose, observability, helm, k8s
logs/                 # logs (audit log, ...)
mlruns/               # MLflow tracking local
notebooks/            # notebooks
references/           # notes, guidelines
scripts/              # helper scripts
src/                  # core code (components, pipelines, serving)
tests/                # tests
main.py               # entrypoint pipeline
pipeline_mlflow_tracking.py
```

## Quick start

### Run full pipeline

```bash
python main.py
```

### Run MinIO (artifact store)

MinIO la S3-compatible object storage. Pipeline se ghi file vao local working dir (mac dinh: `.cache/medicalcare/artifacts`) va tu dong sync len MinIO neu ban set `S3_*` env vars.

```bash
docker compose -f infra/compose/minio.yaml up -d
```

Env mau (co san trong `.env.example`):

- `S3_ENDPOINT_URL=http://localhost:9000`
- `S3_ACCESS_KEY=minioadmin`
- `S3_SECRET_KEY=minioadmin`
- `S3_BUCKET=medicalcare`
- `S3_PREFIX=artifacts`
- `ARTIFACTS_LOCAL_ROOT=.cache/medicalcare/artifacts`

### Run MLflow tracking pipeline

```bash
python pipeline_mlflow_tracking.py
```

### Run FastAPI

```bash
set PYTHONPATH=src
uvicorn medical_ai.api.main:app --host 0.0.0.0 --port 8000
```

### Run Streamlit

```bash
streamlit run apps/streamlit_app.py
```

### Run Airflow (local)

```bash
docker compose -f airflow/docker-compose.yaml up -d
```

### Run observability stack

```bash
docker compose -f infra/compose/observability.yaml up -d
```

## Docs

- docs/architecture.md
- docs/ml-pipeline.md
- docs/serving-api.md
- docs/model-registry.md
- docs/observability.md
- docs/deployment.md
- docs/repo-structure.md
- docs/runbook.md
- docs/roadmap.md
