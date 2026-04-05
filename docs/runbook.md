# Runbook

Muc tieu: so tay van hanh nhanh.

## Neu API loi

- Kiem tra /health/ready va /health/live.
- Kiem tra log stdout (FastAPI) + logs/audit.log.
- Kiem tra MODEL_URI, MODEL_NAME, MODEL_ALIAS, MLflow connectivity.

## Neu model khong load

- /health/ready tra not_ready.
- Kiem tra MODEL_URI (models:/name@alias) va MLflow tracking uri.
- Kiem tra S3/MinIO credentials (artifact store).
- Thu /internal/models/reload.

## Neu Celery job bi stuck

- Kiem tra Redis broker (CELERY_BROKER_URL).
- Kiem tra worker process co chay khong.
- Kiem tra queue length metric <ns>_ml_queue_length.
- Kiem tra Postgres inference_jobs.

## Neu dashboard khong co metric

- Kiem tra /metrics endpoint.
- Kiem tra Prometheus scrape config (infra/observability/prometheus.yml).
- Kiem tra Pushgateway url (PROMETHEUS_PUSHGATEWAY_URL).
- Kiem tra SERVICE_NAME (namespace metrics).

## Neu quality gate fail

- Mo artifacts/reports/model_evaluation/quality_gate.json
- So sanh voi config thresholds trong configs/pipeline/evaluation.yaml (load qua configs/config.yaml manifest)
- Kiem tra metrics.json + confusion_matrix.png

## Neu drift alert bat

- Kiem tra artifacts/drift/drift_report.json
- Re-run stage_10_data_drift.py
- Xem thong ke data tren dashboard

## Neu Airflow DAG fail

- Mo logs trong Airflow UI
- Kiem tra config airflow/configs/airflow/*.yaml
- Kiem tra duong dan PYTHONPATH va requirements.txt
