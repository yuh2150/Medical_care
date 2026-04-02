# Repo Structure

Muc tieu: mo repo khong bi lac.

- apps/: Streamlit app (UI demo)
- airflow/: DAG + docker-compose cho Airflow
- artifacts/: outputs tu pipeline (data, reports, models)
- configs/: config.yaml va params.yaml
- deployments/: values.yaml theo env (dev/staging/prod)
- docs/: tai lieu he thong
- infra/: compose, observability, helm, k8s manifests
- logs/: log files (audit log...)
- mlruns/: MLflow tracking local
- notebooks/: notebooks
- references/: notes, guidelines
- scripts/: helper scripts
- src/: core code (components, pipelines, serving, observability)
- tests/: tests

Entry points chinh:

- main.py: chay full pipeline (all stages)
- pipeline_mlflow_tracking.py: pipeline sample with MLflow
- airflow/dags/training_pipeline_dag.py: DAG training
- src/serving/fastapi_app/main.py: FastAPI service
- apps/streamlit_app.py: Streamlit UI
