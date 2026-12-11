# MedicalCare AI

AI service source lives in this workspace. Frontend and Core integrations live in `D:\Project\MedicalCare\medicalcare-client` and `medicalcare-core`.

The supported staging flow is **Next.js → Core authenticated gateway → Care Agent → Core business APIs**. Booking writes require a preview and explicit confirmation. Clinical tools are disabled by default in both services.

See [staging runbook](ai-agent/STAGING_RUNBOOK.md) and [P0/P1 remediation status](integration/remediation/REPORT.md) for setup, evidence and remaining release holds.

Full AI CPU image build, isolated Linux CI tests and pending GitHub publication: [build/CI runbook](integration/remediation/FULL_AI_CI.md).

## Isolated staging

Requires Docker Desktop and the existing APP source checkouts. Commands below do not start a trainer or publish production images.

```powershell
python ai-agent/staging/prepare.py
docker compose --env-file .cache/care-staging/runtime.env -f ai-agent/staging/compose.yml up -d --build
python ai-agent/staging/e2e.py
```

Open http://127.0.0.1:3330/ai-assistant. Test credentials are generated in the ignored local runtime directory; do not commit or copy them into reports.

## Canonical entry points

- Care Agent: `uvicorn medical_ai.care_agent.api:app --host 127.0.0.1 --port 8081` with `PYTHONPATH=src` and explicit Core/state settings; see `ai-agent/README.md`.
- Full AI API: `uvicorn medical_ai.api.main:app --host 127.0.0.1 --port 8000` with `PYTHONPATH=src`; its additional model/RAG services require their own configuration. It is not required for staging booking.
- Supporting Compose definitions: `infrastructure/compose/` (MinIO, PostgreSQL, observability and integration stores).
- Observability: `docker compose -f infrastructure/compose/observability.yaml up -d`; Grafana binds loopback port 3301 by default, separate from the FE.
- Airflow: pinned 2.11.2/Python 3.12 runtime, isolated PostgreSQL staging, all DAGs paused and training/ingestion execution gates disabled; see [Airflow runbook](airflow/README.md).

See [agent functions and KB/RAG upload guide](ai-agent/AGENTS_AND_KNOWLEDGE_GUIDE.md) for the supported tool catalog, API upload format and review requirements.

Real RAG batch and monitoring staging (5 draft documents, 39 chunks/vectors): [active runbook](integration/rag_staging/README.md). Grafana is on loopback port 13301 and Prometheus on 19090 for this isolated deployment; training/clinical remain disabled.

`/predict` and `/train` legacy placeholders return 410. `/internal/train` returns 503 without a job receipt. Model reload/switch/promotion operations are disabled unless explicitly configured for an approved release workflow. Failed skin/OOD gates, pending medical documents and unapproved KG content remain release holds.

There is no supported Streamlit entry point in this checkout. Research training/evaluation scripts and existing artifacts are retained; they are not part of the staging startup instructions.
