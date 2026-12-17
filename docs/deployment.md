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
uvicorn medical_ai.api.main:app --host 0.0.0.0 --port 8000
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

## Database migrations

Schema được nâng cấp theo các version SQL trong `src/medical_ai/platform/persistence/versions/`.
Chạy trước khi triển khai API/worker (với `DATABASE_URL` trỏ tới DB đích):

```bash
python -m medical_ai.platform.persistence.migrations
```

Runner ghi version vào `schema_migrations` và bỏ qua version đã áp dụng. `DATABASE_INIT_ON_STARTUP=true`
cho phép API tự chạy cùng runner lúc khởi động; trên production nên chạy lệnh migration trong bước deploy
và đặt `DATABASE_INIT_ON_STARTUP=false`. Job cũ không có `owner_id`/`tenant_id` sẽ không truy cập được qua API;
cần đối soát danh tính thực trước khi backfill, tuyệt đối không gán owner mặc định.

## Local: Celery worker

```bash
set PYTHONPATH=src
celery -A medical_ai.workers.worker.celery_app worker -l info
celery -A medical_ai.workers.worker.celery_app beat -l info
```

P1.1: migration `0004_job_delivery.sql` tạo outbox cùng transaction với job. Chỉ chạy
migration trên DB đã xác minh trước khi chạy API/worker phiên bản mới. Beat phải chạy
đúng một instance để quét outbox mỗi 15 giây, khôi phục job quá hạn và gửi lại message
chưa được worker nhận. Trong Helm, bật `celery.enabled=true` sau khi xác nhận migration;
mặc định chart để `false`. Theo dõi số job `queued`/`running` quá hạn và outbox `failed`.
Job `failed` sau retry hữu hạn cần điều tra và redrive thủ công có kiểm soát.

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
- Skin inference remains the existing FastAPI local/ONNX adapter; see ../SKIN_ANALYSIS.md. No new KServe serving stack is provisioned.

## Config theo env

- deployments/dev/values.yaml
- deployments/staging/values.yaml
- deployments/prod/values.yaml
