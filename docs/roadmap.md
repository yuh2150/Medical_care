# Roadmap

## Da hoan thanh

- End-to-end ML pipeline
- MLflow tracking + registry
- FastAPI serving + batch jobs (Celery)
- Streamlit demo app
- Observability stack (metrics/logs/traces)
- Deployment manifests (FastAPI env, KServe spec)

## Chua hoan thanh

- Helm chart templates (infra/helm/medicalcare-mlops/templates)
- Full production CI/CD

## Cai tien tiep theo

- Queue metrics: dashboard + alert cho queue length
- Auto-promote: bat tu dong khi dat threshold
- Audit log: mo rong ghi log cho tat ca action quan trong
- Shadow testing: canary traffic + so sanh output
- Better drift monitoring: prediction drift theo time window
