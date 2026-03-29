# Cấu trúc thư mục chuẩn production microservices cho MedicalCare MLOps Platform (Da liễu)

Mục tiêu: đặc tả kiến trúc thư mục **chuẩn production/microservices** cho **MLOps platform** medicalcare-mlops-platform chuyên da liễu, bao gồm:

- Chuẩn đoán bệnh da liễu bằng mô hình ML/Deep Learning.
- Hệ thống RAG/QA tư vấn & giải thích kết quả dựa trên guideline da liễu.
- Finetuning / continual learning cho mô hình và RAG.
- MLOps full-stack: Data Pipeline (Kafka + Spark), Model Pipeline (MLflow/TFX style), CI/CD (GitHub Actions, Jenkins), Monitoring (Prometheus, Grafana).

Tech stack chính (gợi ý):

- **Ngôn ngữ & Framework ML**: Python, PyTorch/TensorFlow, MLflow.
- **Data Pipeline**: Apache Kafka, Apache Spark (batch + streaming), S3/MinIO.
- **Serving**: FastAPI, KServe, Batch jobs (Spark/Jobs Kubernetes).
- **Infra**: Docker, Kubernetes, Helm, Terraform, Docker Compose.
- **CI/CD**: GitHub Actions, Jenkins.
- **Monitoring & Logging**: Prometheus, Grafana, Loki/ELK, OpenTelemetry.

---

## 1. Cây thư mục tổng thể

```text
medicalcare-mlops-platform/
├── LICENSE
├── README.md
├── Makefile
├── .gitignore
├── .env.example
├── pyproject.toml
├── requirements/
│   ├── base.txt
│   ├── train.txt
│   ├── serving.txt
│   ├── dev.txt
│   └── spark.txt
│
├── configs/
│   ├── global.yaml
│   ├── paths.yaml
│   ├── logging.yaml
│   │
│   ├── data/
│   │   ├── ingestion.yaml
│   │   ├── validation.yaml
│   │   ├── preprocessing.yaml
│   │   └── split.yaml
│   │
│   ├── models/
│   │   ├── vit_classifier.yaml
│   │   ├── cnn_classifier.yaml
│   │   └── ensemble.yaml
│   │
│   ├── training/
│   │   ├── vit_train.yaml
│   │   ├── cnn_train.yaml
│   │   ├── tuning.yaml
│   │   └── callbacks.yaml
│   │
│   ├── serving/
│   │   ├── fastapi.yaml
│   │   ├── kserve.yaml
│   │   └── inference_schema.yaml
│   │
│   ├── monitoring/
│   │   ├── prometheus_rules.yaml
│   │   ├── grafana_dashboards.yaml
│   │   └── drift.yaml
│   │
│   ├── pipelines/
│   │   ├── data_pipeline.yaml
│   │   ├── training_pipeline.yaml
│   │   ├── evaluation_pipeline.yaml
│   │   └── deployment_pipeline.yaml
│   │
│   ├── rag/
│   │   ├── vector_store.yaml
│   │   ├── retriever.yaml
│   │   └── qa_pipeline.yaml
│
├── data/
│   ├── raw/
│   ├── external/
│   ├── interim/
│   ├── processed/
│   ├── features/
│   ├── annotations/
│   └── schemas/
│
├── artifacts/
│   ├── experiments/
│   ├── metrics/
│   ├── reports/
│   ├── predictions/
│   └── drift/
│
├── docs/
│   ├── architecture/
│   ├── api/
│   ├── runbooks/
│   ├── adr/
│   └── diagrams/
│
├── notebooks/
│   ├── eda/
│   ├── modeling/
│   ├── error_analysis/
│   └── experiments/
│
├── references/
│   ├── data_dictionary.md
│   ├── label_definition.md
│   ├── dermatology_guidelines/
│   └── experiment_notes/
│
├── reports/
│   ├── figures/
│   ├── evaluation/
│   ├── drift/
│   └── business/
│
├── models/
│   ├── checkpoints/
│   ├── exported/
│   ├── registry/
│   └── calibration/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── e2e/
│   ├── performance/
│   └── smoke/
│
├── scripts/
│   ├── bootstrap.sh
│   ├── run_data_pipeline.sh
│   ├── run_training.sh
│   ├── run_evaluation.sh
│   ├── register_model.sh
│   ├── deploy_model.sh
│   └── backfill_embeddings.sh
│
├── src/
│   ├── __init__.py
│   │
│   ├── common/
│   │   ├── constants.py
│   │   ├── enums.py
│   │   ├── exceptions.py
│   │   ├── schemas/
│   │   ├── utils/
│   │   └── logging/
│   │
│   ├── data/
│   │   ├── ingestion/
│   │   │   ├── kafka_consumer.py
│   │   │   ├── kafka_producer.py
│   │   │   ├── s3_loader.py
│   │   │   └── connectors.py
│   │   │
│   │   ├── validation/
│   │   │   ├── schema_check.py
│   │   │   ├── image_quality_check.py
│   │   │   ├── label_consistency.py
│   │   │   └── data_drift_baseline.py
│   │   │
│   │   ├── preprocessing/
│   │   │   ├── clean_metadata.py
│   │   │   ├── image_transforms.py
│   │   │   ├── normalize.py
│   │   │   └── augmentations.py
│   │   │
│   │   ├── feature_engineering/
│   │   │   ├── tabular_features.py
│   │   │   ├── embedding_features.py
│   │   │   └── fusion_features.py
│   │   │
│   │   ├── labeling/
│   │   │   ├── taxonomy.py
│   │   │   ├── map_labels.py
│   │   │   └── consensus_labels.py
│   │   │
│   │   ├── splitting/
│   │   │   ├── stratified_split.py
│   │   │   ├── patientwise_split.py
│   │   │   └── fold_builder.py
│   │   │
│   │   └── spark_jobs/
│   │       ├── preprocess_images.py
│   │       ├── metadata_join.py
│   │       ├── build_training_table.py
│   │       └── publish_features.py
│   │
│   ├── pipelines/
│   │   ├── data_pipeline.py
│   │   ├── training_pipeline.py
│   │   ├── evaluation_pipeline.py
│   │   ├── deployment_pipeline.py
│   │   └── orchestration/
│   │       ├── mlflow_runner.py
│   │       ├── pipeline_registry.py
│   │       └── hooks.py
│   │
│   ├── models/
│   │   ├── base/
│   │   │   ├── dataset.py
│   │   │   ├── trainer.py
│   │   │   ├── evaluator.py
│   │   │   └── predictor.py
│   │   │
│   │   ├── vit_classifier/
│   │   │   ├── model.py
│   │   │   ├── dataloader.py
│   │   │   ├── preprocessing.py
│   │   │   ├── losses.py
│   │   │   ├── metrics.py
│   │   │   ├── train.py
│   │   │   ├── evaluate.py
│   │   │   ├── predict.py
│   │   │   ├── export.py
│   │   │   └── explainability.py
│   │   │
│   │   ├── cnn_classifier/
│   │   │   ├── model.py
│   │   │   ├── dataloader.py
│   │   │   ├── preprocessing.py
│   │   │   ├── losses.py
│   │   │   ├── metrics.py
│   │   │   ├── train.py
│   │   │   ├── evaluate.py
│   │   │   ├── predict.py
│   │   │   └── export.py
│   │   │
│   │   ├── tuning/
│   │   │   ├── search_space.py
│   │   │   ├── objective.py
│   │   │   └── run_tuning.py
│   │   │
│   │   └── registry/
│   │       ├── register.py
│   │       ├── promote.py
│   │       └── rollback.py
│   │
│   ├── evaluation/
│   │   ├── classification_report.py
│   │   ├── confusion_matrix.py
│   │   ├── calibration.py
│   │   ├── robustness.py
│   │   ├── fairness.py
│   │   └── error_analysis.py
│   │
│   ├── serving/
│   │   ├── fastapi_app/
│   │   │   ├── main.py
│   │   │   ├── api/
│   │   │   │   ├── health.py
│   │   │   │   ├── predict.py
│   │   │   │   ├── explain.py
│   │   │   │   └── metrics.py
│   │   │   ├── schemas/
│   │   │   ├── dependencies/
│   │   │   ├── service/
│   │   │   │   ├── inference_service.py
│   │   │   │   ├── postprocess.py
│   │   │   │   └── model_loader.py
│   │   │   └── middleware/
│   │   │
│   │   ├── kserve/
│   │   │   ├── predictor.py
│   │   │   ├── transformer.py
│   │   │   └── model_repository/
│   │   │
│   │   └── batch/
│   │       ├── batch_inference.py
│   │       └── write_predictions.py
│   │
│   ├── monitoring/
│   │   ├── metrics_exporter.py
│   │   ├── drift_detector.py
│   │   ├── data_quality_monitor.py
│   │   ├── latency_monitor.py
│   │   ├── alerting.py
│   │   └── dashboards/
│   │
│   ├── mlflow_utils/
│   │   ├── tracking.py
│   │   ├── artifacts.py
│   │   ├── model_registry.py
│   │   └── signatures.py
│   │
│   ├── visualization/
│   │   ├── exploration.py
│   │   ├── training_curves.py
│   │   ├── model_comparison.py
│   │   └── drift_plots.py
│   │
│   ├── rag/
│   │   ├── indexing/
│   │   │   ├── build_dermatology_guidelines_index.py
│   │   │   ├── build_faq_index.py
│   │   │   └── build_research_papers_index.py
│   │   │
│   │   ├── vector_store/
│   │   │   ├── chroma_store.py
│   │   │   ├── qdrant_store.py
│   │   │   └── pinecone_store.py
│   │   │
│   │   ├── retrievers/
│   │   │   ├── guideline_retriever.py
│   │   │   ├── patient_context_retriever.py
│   │   │   └── hybrid_retriever.py
│   │   │
│   │   ├── pipelines/
│   │   │   ├── diagnosis_explanation_rag.py
│   │   │   └── qa_chatbot_pipeline.py
│   │   │
│   │   └── prompts/
│   │       ├── diagnosis_system_prompts.yaml
│   │       └── qa_system_prompts.yaml
│
├── infra/
│   ├── docker/
│   │   ├── Dockerfile.train
│   │   ├── Dockerfile.api
│   │   ├── Dockerfile.spark
│   │   ├── Dockerfile.monitoring
│   │   └── Dockerfile.kserve
│   │
│   ├── kubernetes/
│   │   ├── namespaces/
│   │   ├── configmaps/
│   │   ├── secrets/
│   │   ├── storage/
│   │   ├── jobs/
│   │   │   ├── train-job.yaml
│   │   │   ├── evaluate-job.yaml
│   │   │   └── batch-inference-job.yaml
│   │   ├── deployments/
│   │   │   ├── fastapi.yaml
│   │   │   ├── mlflow.yaml
│   │   │   ├── kafka.yaml
│   │   │   ├── spark.yaml
│   │   │   └── monitoring.yaml
│   │   ├── services/
│   │   ├── ingress/
│   │   ├── hpa/
│   │   └── kserve/
│   │       └── inference-service.yaml
│   │
│   ├── helm/
│   │   └── medicalcare-mlops/
│   │       ├── Chart.yaml
│   │       ├── values.yaml
│   │       └── templates/
│   │
│   ├── terraform/
│   │   ├── modules/
│   │   ├── environments/
│   │   │   ├── dev/
│   │   │   ├── staging/
│   │   │   └── prod/
│   │   └── bootstrap/
│   │
│   └── compose/
│       └── docker-compose.local.yml
│
├── .github/
│   └── workflows/
│       ├── ci.yaml
│       ├── train.yaml
│       ├── deploy-api.yaml
│       ├── deploy-model.yaml
│       └── monitoring-check.yaml
│
├── jenkins/
│   ├── Jenkinsfile
│   ├── Jenkinsfile.train
│   └── shared-library/
│
└── deployments/
    ├── dev/
    ├── staging/
    └── prod/
```

---

## 2. Giải thích theo khối chức năng

### 2.1 Configs & requirements

- `requirements/`: chia nhỏ dependency cho từng loại workload (train, serving, spark, dev) → build image nhanh, giảm bloat.
- `configs/`: quản lý cấu hình tập trung theo domain:
  - `data/`: ingestion, validation, preprocessing, split.
  - `models/`, `training/`: định nghĩa hyperparams cho từng kiến trúc (ViT, CNN, ensemble).
  - `serving/`: cấu hình FastAPI, KServe, schema request/response chuẩn y tế.
  - `monitoring/`: rule Prometheus, mapping dashboard Grafana, drift threshold.
  - `pipelines/`: mô tả high-level cho data/training/evaluation/deployment pipelines.
  - `rag/`: cấu hình vector store, retriever, chain RAG.

### 2.2 Data & Artifacts

- `data/`: tuân thủ pattern raw → interim → processed → features, kèm `schemas/` cho contract giữa Kafka/Spark/serving.
- `artifacts/`: nơi lưu kết quả chạy pipeline (experiments, metrics, reports, predictions, drift) – hữu ích cho audit & compliance.

### 2.3 Tài liệu & phân tích

- `docs/`: kiến trúc, API, runbook vận hành, ADR (Architecture Decision Records), diagrams.
- `notebooks/`: EDA, modeling, error analysis, experiment ad-hoc (không đưa logic production vào đây).
- `references/`: domain knowledge (data dictionary, định nghĩa nhãn, guideline da liễu) → dùng làm nguồn cho RAG.
- `reports/`: báo cáo cho business, evaluation định kỳ, phân tích drift.

### 2.4 Source code chính (`src/`)

#### 2.4.1 `src/common/`

- Chứa constants, enums, exceptions, schemas chung, utils, logging → tránh lặp code giữa các service.

#### 2.4.2 `src/data/`

- **ingestion/**: Kafka consumer/producer, loader từ S3/MinIO, connector đến nguồn dữ liệu khác.
- **validation/**: kiểm tra schema, chất lượng ảnh, tính nhất quán label, baseline drift.
- **preprocessing/**: làm sạch metadata, transform ảnh (resize, crop, normalize), augmentations.
- **feature_engineering/**: feature tabular, embedding, fusion (multi-modal).
- **labeling/**: taxonomy bệnh da liễu, mapping label, consensus labels.
- **splitting/**: chiến lược chia train/val/test (patient-wise, stratified, folds).
- **spark_jobs/**: job Spark cho scale-out ETL và feature table.

#### 2.4.3 `src/pipelines/`

- Định nghĩa các pipeline end-to-end (data, training, evaluation, deployment) + orchestration helpers (`mlflow_runner`, `pipeline_registry`).

#### 2.4.4 `src/models/`

- `base/`: lớp trừu tượng dataset/trainer/evaluator/predictor.
- `vit_classifier/`, `cnn_classifier/`: implementation cụ thể cho bài toán ảnh da liễu.
- `tuning/`: hyperparameter search (Optuna/Kubeflow/TensorBoard).
- `registry/`: thao tác với model registry (đăng ký, promote, rollback version).

#### 2.4.5 `src/evaluation/`

- Báo cáo classification, confusion matrix, calibration, robustness, fairness, error analysis.

#### 2.4.6 `src/serving/`

- `fastapi_app/`: API online inference cho mô hình da liễu (health, predict, explain, metrics).
- `kserve/`: entrypoint cho KServe InferenceService.
- `batch/`: batch inference trên bảng dữ liệu lớn, ghi lại predictions.

#### 2.4.7 `src/monitoring/`

- Export metrics, phát hiện drift, monitor chất lượng dữ liệu & latency, gửi alert.

#### 2.4.8 `src/mlflow_utils/` & `src/visualization/`

- Tiện ích làm việc với MLflow (tracking, artifacts, registry, signatures) và code visualization cho training curves, model comparison, drift plots.

### 2.5 Khối RAG/QA (`src/rag/`)

- `indexing/`: build index từ `references/dermatology_guidelines`, FAQ, paper da liễu.
- `vector_store/`: triển khai store (Chroma, Qdrant, Pinecone) với interface thống nhất.
- `retrievers/`: retriever theo bối cảnh bệnh nhân, guideline, hybrid.
- `pipelines/`: pipeline RAG cho giải thích chẩn đoán và chatbot QA y khoa.
- `prompts/`: prompt template chuẩn hóa cho diagnosis & QA (giúp kiểm soát quality & safety).

### 2.6 Infra & CI/CD

- `infra/`: Dockerfiles cho từng service (train/api/spark/monitoring/kserve), manifest Kubernetes (jobs, deployments, services, ingress, HPA, KServe), Helm chart, Terraform cho cloud infra, Docker Compose cho local stack.
- `.github/workflows/` + `jenkins/`: pipeline CI/CD cho build, test, train, deploy API/model, kiểm tra monitoring.

### 2.7 Tests & Scripts

- `tests/`: unit, integration, e2e, performance, smoke → bao phủ mọi khối (data, model, serving, app_platform).
- `scripts/`: script automation (bootstrap môi trường, chạy pipeline data/training/evaluation, đăng ký & deploy model, backfill embeddings cho RAG).

---

## 3. Cách dùng file này

- Xem như **spec kiến trúc chính thức** cho repo MedicalCare MLOps.
- Khi tạo service/pipeline mới, hãy đảm bảo:
  - Đặt code đúng thư mục domain (data/models/serving/rag).
  - Cấu hình nằm trong `configs/` thay vì hard-code.
  - CI/CD & monitoring được cập nhật tương ứng (workflow, dashboard, alert rule).

Trong giai đoạn đầu, bạn có thể triển khai theo từng bước nhỏ:

1. Lập trình `src/data`, `src/models`, `src/serving`, `src/mlflow_utils`, `src/monitoring` (ML platform core).
2. Thêm `src/rag` cho QA/giải thích chẩn đoán dựa trên `references/dermatology_guidelines`.
3. Chuẩn hóa CI/CD, monitoring, drift detection khi bắt đầu có traffic thực.

