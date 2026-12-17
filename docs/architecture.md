# System Architecture

Muc tieu: mo ta toan bo he thong va moi quan he giua cac thanh phan.

## Tong quan he thong

He thong gom 3 lop chinh:

- ML pipeline (ingestion -> validation -> transformation -> training -> evaluation -> registry -> packaging -> deployment)
- Serving (FastAPI + Celery batch worker + Postgres + S3)
- Observability (Prometheus, Grafana, Loki, Tempo, OTEL)

## End-to-end flow

1. Skin preparation validates Google SCIN into artifacts/scin/prepared (case and duplicate grouping).
2. Data validation kiem tra metadata + anh, ghi report vao artifacts/data_validation.
3. Data transformation tao split train/val/test va transforms_config.json.
4. SCIN training uses EfficientNet-B0, separate calibration and explicit held-out evaluation; see ../SKIN_ANALYSIS.md.
5. Evaluation tinh metrics + quality gate + report (metrics.json, quality_gate.json, confusion_matrix, calibration...).
6. Registry dang ky model vao MLflow Registry, gan alias (champion/candidate/shadow).
7. Packaging tao model artifacts (torchscript/onnx/mlflow pyfunc).
8. Deployment tao manifest (FastAPI env hoac KServe spec).
9. Serving load model theo alias (MLflow) de predict real-time va batch.
10. Monitoring thu thap metrics/logs/traces + canh bao.

## Kien truc (mermaid)

```mermaid
graph TD
  subgraph ML_Pipeline
    Ingestion[Data Ingestion] --> Validation[Data Validation]
    Validation --> Transformation[Data Transformation]
    Transformation --> Training[Model Training]
    Training --> Evaluation[Model Evaluation + Quality Gate]
    Evaluation --> Registry[MLflow Model Registry]
    Evaluation --> Packaging[Model Packaging]
    Registry --> Deployment[Deployment Manifests]
    Transformation --> Drift[Data Drift]
    Ingestion --> Schema[Schema Enforcement]
    Transformation --> BatchPred[Batch Prediction]
  end

  subgraph Orchestration
    Airflow[Airflow DAG] --> Ingestion
    Airflow --> Validation
    Airflow --> Transformation
    Airflow --> Training
    Airflow --> Evaluation
  end

  subgraph Serving
    FastAPI[FastAPI Service]
    Worker[Celery Worker]
    DB[(Postgres)]
    S3[(S3/MinIO)]
    FastAPI --> DB
    FastAPI --> S3
    FastAPI --> Worker
    Worker --> DB
    Worker --> S3
    Registry --> FastAPI
  end

  subgraph Observability
    Prometheus[Prometheus]
    Pushgateway[Pushgateway]
    Grafana[Grafana]
    Loki[Loki]
    Tempo[Tempo]
    Otel[OTEL Collector]
  end

  FastAPI --> Prometheus
  Worker --> Prometheus
  FastAPI --> Otel
  Worker --> Otel
  Prometheus --> Grafana
  Loki --> Grafana
  Tempo --> Grafana
  Otel --> Tempo
  FastAPI --> Loki
  Worker --> Loki

  Streamlit[Streamlit App] --> Training
```

## Dich vu va quan he

- Airflow chay DAG medicalcare_training_pipeline de orchestration cac stage core.
- MLflow duoc dung cho tracking (params/metrics/artifacts) va registry.
- FastAPI load model qua MLflow alias (MODEL_NAME + MODEL_ALIAS) hoac MODEL_URI.
- Celery worker xu ly batch jobs, cap nhat trang thai vao Postgres.
- File upload cho /v1/predict va /v1/jobs duoc luu vao S3 (boto3).
- Observability:
  - Metrics: Prometheus scrape /metrics va Pushgateway
  - Logs: JSON stdout -> Promtail -> Loki
  - Traces: OTEL -> Tempo
  - Dashboard va alert tren Grafana/Prometheus
