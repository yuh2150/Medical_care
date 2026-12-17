# MedicalCare AI

AI service source lives in this workspace. Frontend and Core integrations live in `D:\Project\MedicalCare\medicalcare-client` and `medicalcare-core`.

The supported staging flow is **Next.js → Core authenticated gateway → Care Agent → Core business APIs**. Booking writes require a preview and explicit confirmation. Clinical tools are disabled by default in both services.

See [staging runbook](ai-agent/STAGING_RUNBOOK.md) and [P0/P1 remediation status](integration/remediation/REPORT.md) for setup, evidence and remaining release holds.

Full AI CPU image build, isolated Linux tests and GitHub CI results: [build/CI runbook](integration/remediation/FULL_AI_CI.md).

Local gateway inference for both embeddings and LLM: [LiteLLM setup and smoke tests](integration/litellm/README.md).

## Isolated staging

Requires Docker Desktop and the existing APP source checkouts. Commands below do not start a trainer or publish production images.

```powershell
python ai-agent/staging/prepare.py
docker compose --env-file .cache/care-staging/runtime.env -f ai-agent/staging/compose.yml up -d --build
python ai-agent/staging/e2e.py
```

Open http://127.0.0.1:3330/ai-assistant. Test credentials are generated in the ignored local runtime directory; do not commit or copy them into reports.

## Canonical entry points

The application is one installable package under `src/medical_ai/`. Install the
locked development environment with `uv sync --frozen --group knowledge-graph`.
Use `uv run medicalcare-ai --help` (or `python -m medical_ai --help`) to discover
the API and worker process commands. From a source checkout without installation,
set `PYTHONPATH=src` first.

```powershell
uv run medicalcare-ai api --host 127.0.0.1 --port 8000
uv run medicalcare-ai worker --loglevel INFO
```

Both commands consume the existing validated environment settings and retain the
authentication, clinical, and release gates. Historical Uvicorn/Celery import
paths remain compatibility aliases. ML commands are
`python -m medical_ai.ml.pipelines.runner` (the historical ingestion-only default)
and `python -m medical_ai.ml.pipelines.full_training` (explicit full training).
They are operator commands, not staging startup steps; this refactor does not
run training, approval, or model promotion.

See [architecture and migration notes](ARCHITECTURE.md) and the
[script catalog](scripts/README.md) for retained compatibility and research tooling.

- Care Agent API: `uvicorn medical_ai.care_agent.api:create_app --factory --host 127.0.0.1 --port 8010` with `PYTHONPATH=src` and explicit Core/state settings; agents live in `medical_ai/agents`. See `ai-agent/README.md`.
- Full AI API: `medicalcare-ai api --host 127.0.0.1 --port 8000`; its additional model/RAG services require their own configuration. It is not required for staging booking.
- Supporting Compose definitions: `infrastructure/compose/` (MinIO, PostgreSQL, observability and integration stores).
- Observability: `docker compose -f infrastructure/compose/observability.yaml up -d`; Grafana binds loopback port 3301 by default, separate from the FE.
- Airflow: pinned 2.11.2/Python 3.12 runtime, isolated PostgreSQL staging, all DAGs paused and training/ingestion execution gates disabled; see [Airflow runbook](airflow/README.md).

See [agent functions and KB/RAG upload guide](ai-agent/AGENTS_AND_KNOWLEDGE_GUIDE.md) for the supported tool catalog, API upload format and review requirements.

Real RAG batch and monitoring staging (5 draft documents, 39 chunks/vectors): [active runbook](integration/rag_staging/README.md). Grafana is on loopback port 13301 and Prometheus on 19090 for this isolated deployment; training/clinical remain disabled.

`/predict` and `/train` legacy placeholders return 410. `/internal/train` returns 503 without a job receipt. Model reload/switch/promotion operations are disabled unless explicitly configured for an approved release workflow. Failed skin/OOD gates, pending medical documents and unapproved KG content remain release holds.

There is no supported Streamlit entry point in this checkout. Research training/evaluation scripts and existing artifacts are retained; they are not part of the staging startup instructions.

## Skin Disease Classification — Kaggle 22 classes

The active pipeline uses pinned `pacificrm/skindiseasedataset` version6 and EfficientNet-B0,
with ordered English/Vietnamese mapping, duplicate-group split, staged fine-tuning, calibration,
Grad-CAM/Grad-CAM++, ONNX CPU inference and existing FastAPI/LangGraph integration.
See [implementation, dataset audit, commands and actual validation](SKIN_ANALYSIS.md).
For `env_cv`, controlled generalization ablations, attribution diagnostics and scoped API
benchmarks, see [training guide and experiment status](SKIN_GENERALIZATION.md).
For upload → model → conversation memory → RAG/Knowledge Graph, see
[Skin Agent API flow and safety scope](SKIN_AGENT_FLOW.md).
Current research plan: 5 head epochs + at most45 fine-tuning epochs, batch64 after a
measured RTX5060Ti profile, per-epoch resume checkpoints and MLflow failure tracking.

The authenticated `/v1/agents/skin-analysis` accepts1–5 images plus optional caller-supplied
history and XAI selection. No frontend. Metadata is optional and is not fabricated or inferred
from an image. Unknown_Normal is not OOD detection or confirmation of health.

SCIN/PASSION workflows/checkpoints remain explicit legacy profiles for reproducibility.
Only bounded technical checks/smoke have run; full training and clinical release remain blocked
pending source-rights, label/data audit and experiment review. Smoke accuracy is not clinical evidence.
