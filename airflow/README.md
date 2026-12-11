# Airflow Python 3.12 staging

Runtime: Airflow **2.11.2**, Python **3.12**, official Linux base pinned by digest. It uses its own Airflow/PostgreSQL dependency set. The main AI `requirements.txt`/torch/MLflow packages are deliberately not installed in the scheduler. The optional upstream `chardet` dependency is pinned with a wheel hash to remove an incompatible requests warning; `python -m pip check` passes.

This is a new isolated staging metadata database, not an in-place migration of an existing Airflow database. No existing DAG-run history or production credentials are imported.

```powershell
.venv/Scripts/python.exe airflow/prepare.py
docker build -f airflow/Dockerfile -t medicalcare-airflow:py312 .
docker compose --env-file .cache/airflow-staging/runtime.env -f airflow/docker-compose.yaml --profile airflow up -d --wait postgres airflow-webserver airflow-scheduler
.venv/Scripts/python.exe airflow/staging_check.py
```

On later runs reuse `.cache/airflow-staging/runtime.env`; `prepare.py` refuses silent rotation. UI: http://127.0.0.1:18080, user `staging-admin`; password is generated in that ignored file. No shared/default admin password is used. Core/FE/Care ports and volumes are separate.

All four DAGs have `schedule=None`, `catchup=False`, and `is_paused_upon_creation=True`. Compose fixes both `MEDICALCARE_TRAINING_ENABLED=false` and `MEDICALCARE_RAG_INGESTION_ENABLED=false`. Unpausing or manually triggering a training DAG cannot bypass the execution guard. Every training stage checks the guard before importing model components or contacting MLflow/storage. This image is validated for orchestration and disabled training DAG parsing; execution of an approved ML training workload requires a separate validated application runtime.

`staging_check.py` validates project identity, web health, PostgreSQL health and scheduler heartbeat, checks all eight disabled execution boundaries, then briefly unpauses only `medicalcare_runtime_smoke`. The actual scheduler runs its single benign Python task. The runner pauses it in a `finally` block and asserts there are no DAG runs outside that allowlisted validation DAG. No training, calibration, document upload or clinical action occurs. Evidence: `integration/remediation/evidence/airflow-results.json`.

To stop only Airflow staging, preserve its DB/log volumes and key file:

```powershell
docker compose --env-file .cache/airflow-staging/runtime.env -f airflow/docker-compose.yaml --profile airflow stop
```

## CI validation

The same image is built in the reusable CI workflow. Its DAG test has networking disabled and uses an ephemeral SQLite metadata DB solely for validation:

```powershell
docker run --rm --network none -e AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/airflow-validation.db --entrypoint bash medicalcare-airflow:py312 -ec 'airflow db migrate > /tmp/migration.log && python /opt/medicalcare/verify_runtime.py --execute-smoke'
```

The runtime verifier parses and serializes all DAGs, validates schedules and pause defaults, rejects disabled training/ingestion calls and executes only the smoke DAG. It also asserts torch/MLflow/AI container code was never imported. Normal staging uses PostgreSQL 16, not SQLite.

## RAG ingestion DAG

Hướng dẫn từng bước, override opt-in và monitor: [INGEST_AND_MONITOR.md](INGEST_AND_MONITOR.md). Base Compose vẫn giữ ingestion tắt; chưa có endpoint/token thật thì không chạy upload.

The RAG DAG now calls the canonical authenticated `/v1/rag/upload` HTTP endpoint, rather than importing the AI container into the scheduler. Parsing, embedding, indexing and governance stay in that API. Upload is not model training and does not grant clinical approval.

The DAG remains disabled in this staging configuration. A future ingestion deployment needs a separate configuration with an explicitly enabled ingestion gate, read-only input-data mount, network access to a configured HTTPS RAG origin, `RAG_INGEST_TOKEN` from a secret store, and optionally `RAG_API_CA_FILE`. Never pass tokens in DAG params/XCom. Supply an explicit `tenant_id`, `dataset_folder` and `dataset_name`; paths must remain below `MEDICALCARE_INGEST_ROOT` (default `/opt/airflow/data`). Batches are bounded to 100 PDF/DOCX/TXT files, 20MiB each. Canonical upload deduplicates retries; partial batch failures do not roll back earlier uploads. Receipts list document IDs/status only and require governance review. The DAG performs no approval or promotion operation.

For the direct upload path and the full agent catalog, see [AGENTS_AND_KNOWLEDGE_GUIDE.md](../ai-agent/AGENTS_AND_KNOWLEDGE_GUIDE.md).

Version/installation references: [Airflow 2.11.2 release notes](https://airflow.apache.org/docs/apache-airflow/2.11.2/release_notes.html), [official image and constraints guidance](https://airflow.apache.org/docs/apache-airflow/2.11.0/installation/index.html).
