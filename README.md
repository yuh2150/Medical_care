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

## Skin research integration: SCIN / EfficientNet-B0

The canonical FastAPI API now supports an explicitly configured EfficientNet-B0 research
artifact through the same local predictor, image resolver, uncertainty policy and tenant-bound
Grad-CAM store as ViT. Existing ViT imports remain compatible. The application default is
unchanged; EfficientNet currently **always abstains** because no SCIN candidate is qualified.
Missing local artifacts with `SKIN_MODEL_PROVIDER=local` do not fall back to MLflow.

The reference [MTC-Hackathon](https://github.com/hassan1brahim/MTC-Hackathon/tree/f4260a0e1594be39277bd80a6a646eb96fed5eb1)
was audited at commit `f4260a0e1594be39277bd80a6a646eb96fed5eb1`. Its weights strict-load,
but source/weight licensing and training split provenance are unverified. Its eight output
names match SCIN self-reported categories; they are not eight validated disease diagnoses.
The reported 98.96% accuracy is unverified. No upstream application code or weights are
included in a deployed release. The staging model was independently smoke-trained using
the [Apache-2.0 timm ImageNet backbone](https://huggingface.co/timm/efficientnet_b0.ra_in1k).

[SCIN](https://github.com/google-research-datasets/scin) is provided by Google and collaborators
under the [SCIN Data Use License](https://github.com/google-research-datasets/scin/blob/main/LICENSE),
including attribution and prohibition of re-identification. It is not the CC BY-NC license
claimed by the reference README. Original data is preserved; no disease labels are invented.
The source metadata contains 5,033 cases / 10,407 image paths. Only a **32-case / 68-image
research subset** was downloaded and verified in this run, with dermatologist dominant
differential labels Eczema/Urticaria. These are smoke targets, not newly released classes.

Run from this repo with Python 3.12 and `PYTHONPATH=src`:

```powershell
uv sync --group training
$env:PYTHONPATH='src'
$env:HF_HOME=(Join-Path (Get-Location) '.cache/huggingface')
python -m scripts.scin_pipeline inspect --output artifacts/scin/metadata-audit.json
python -m scripts.scin_pipeline prepare --classes Eczema Urticaria --cases-per-class 16 --download --output artifacts/scin/new-dataset-version
python -m scripts.scin_pipeline smoke-train --dataset artifacts/scin/new-dataset-version --output artifacts/scin/new-training-version --max-batches 4
python -m scripts.benchmark_skin_model --checkpoint artifacts/scin/new-training-version/model.pt --metadata artifacts/scin/new-training-version/metadata.json --output artifacts/scin/new-export-version --export
```

`inspect`/`prepare` expect the official `scin_cases.csv`, `scin_labels.csv` and `LICENSE`
under `artifacts/scin/source`. Downloads are confined to official public image keys.
Preparation hashes and decodes all selected images, groups case IDs plus byte/pixel and
dHash duplicate candidates before splitting, and writes source provenance. Balancing and
augmentation never touch validation/calibration/test. CPU smoke training updates the head
for a bounded number of batches; it is **not full backbone fine-tuning**. The two-case
calibration and two-case test subsets remain unused; this sample cannot qualify a model.
Benchmarking uses synthetic input and reports 5 warmups / 30 warm requests, model-only
latency, whole-process RSS, artifact size and Torch/ONNX parity. It is not clinical evaluation.

Serving configuration (paths must identify matching versioned artifacts):

```dotenv
SKIN_MODEL_PROVIDER=local
SKIN_MODEL_RUNTIME=onnx
MODEL_NAME=scin-smoke-research
SKIN_MODEL_CHECKPOINT=artifacts/scin/smoke_training_v2/model.pt
SKIN_MODEL_METADATA=artifacts/scin/smoke_benchmark_v2/metadata.json
SKIN_MODEL_ONNX=artifacts/scin/smoke_benchmark_v2/model.onnx
```

ONNX classification uses CPUExecutionProvider. Grad-CAM uses matching FP32 PyTorch weights;
normal classification disables gradients and explanation hooks are serialized with forwards.
ONNX and checkpoint hashes, class order and preprocessing are checked before use. Temperature
and OOD artifacts must match the checkpoint and metadata; no existing ViT calibration is reused.
Basic quality checks reject images below 96 pixels on either side or grayscale standard
deviation below 2; these are conservative information checks, not validated blur/skin detectors.

Staging uses the **existing full API**, not a new Flask app:

```powershell
python -m integration.final_validation.skin_runtime
# Separate terminal, after normal staging preparation and gateway config generation:
docker compose --env-file .cache/care-staging/runtime.env --env-file .cache/litellm-staging/compose.env -f ai-agent/staging/compose.yml -f integration/litellm/staging.override.yaml -f integration/final_validation/skin.override.yaml up -d --build api web
python -m integration.final_validation.skin_probe
node ../medicalcare-client/scripts/e2e/staging/skin.cjs
```

Open [Admin model validation](http://127.0.0.1:3330/admin/skin-model). Core requires Admin,
`SKIN_RESEARCH_ENABLED=true`, `STAGING_ISOLATED=true` and `DEPLOYMENT_ENVIRONMENT=staging`.
It uses the existing HTTPS gateway and server-issued `ml:infer` JWT; browser credentials
never reach AI. Core refuses non-abstaining research results. The UI displays uncertainty
and an authenticated Grad-CAM blob, never a confirmed diagnosis or confidence-derived severity.
The feature is disabled by default and cannot be enabled in production by its flag alone.

The inference API remains `POST /v1/predict` with a color PNG/JPEG/WebP multipart `file`
(10 MiB max), authenticated `ml:infer` scope. For research, expect `status=ABSTAINED`,
`calibrated_confidence=null`, and reasons including `MODEL_NOT_QUALIFIED`,
`CALIBRATION_UNAVAILABLE`, `OOD_NOT_VALIDATED`. Retrieve explanations using the existing
`GET /v1/vision/artifacts/{id}` with the same tenant. Insufficient images return `INVALID_IMAGE`;
unavailable artifacts return `MODEL_UNAVAILABLE`. The Core research bridge maps insufficient
quality to a validation error and does not expose internal storage/model paths.

For measured results, cleanup decisions, P0/P1/P2 blockers and acceptance evidence, see
[Skin integration report](../verification/SKIN_MODEL_INTEGRATION.md). Full training, expanded
taxonomy, external OOD, calibration, subgroup evaluation, INT8 accuracy qualification and
production selection are still pending. Original ViT experiments, datasets, research evidence,
database volumes and all existing release gates are preserved.
